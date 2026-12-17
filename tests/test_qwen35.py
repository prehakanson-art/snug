"""Qwen3.5 / Qwen3.8 hybrid architecture (Gated DeltaNet + gated attention): our streamed fp32 forward vs transformers."""
import json

import numpy as np
import pytest
import torch

from snug.arch import chunk_gated_delta, get_arch, l2norm
from snug.ckpt import Checkpoint
from snug.evaluate import stream_hidden
from snug.events import Emitter

from conftest import make_tiny_qwen35


class Quiet(Emitter):
    def _human(self, ev):
        pass


def _recurrent(q, k, v, g, beta, state=None):
    """Token-by-token gated delta rule (transformers' torch_recurrent_gated_delta_rule semantics)."""
    B, T, H, Dk = k.shape
    S = torch.zeros(B, H, Dk, v.shape[-1], dtype=torch.float64) if state is None else state.double()
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    q = q * Dk ** -0.5
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kv = (S * k[:, t, :, :, None]).sum(-2)
        S = S + k[:, t, :, :, None] * ((v[:, t] - kv) * beta[:, t, :, None])[:, :, None, :]
        out.append((S * q[:, t, :, :, None]).sum(-2))
    return torch.stack(out, 1), S


def test_chunk_gated_delta_matches_recurrence():
    g_ = torch.Generator().manual_seed(0)
    B, T, H, Dk, Dv = 2, 150, 3, 16, 8          # T not a multiple of the 64 chunk, several chunks
    q = l2norm(torch.randn(B, T, H, Dk, generator=g_))
    k = l2norm(torch.randn(B, T, H, Dk, generator=g_))
    v = torch.randn(B, T, H, Dv, generator=g_)
    g = -torch.rand(B, T, H, generator=g_) * 0.5
    beta = torch.rand(B, T, H, generator=g_)
    o, S = chunk_gated_delta(q, k, v, g, beta)
    ro, rS = _recurrent(q, k, v, g, beta)
    assert float((o.double() - ro).abs().max()) < 1e-4
    assert float((S.double() - rS).abs().max()) < 1e-4
    # state carry: two halves == whole sequence
    o1, S1 = chunk_gated_delta(q[:, :70], k[:, :70], v[:, :70], g[:, :70], beta[:, :70])
    o2, S2 = chunk_gated_delta(q[:, 70:], k[:, 70:], v[:, 70:], g[:, 70:], beta[:, 70:], state=S1)
    assert float((torch.cat([o1, o2], 1).double() - ro).abs().max()) < 1e-4
    assert float((S2.double() - rS).abs().max()) < 1e-4


@pytest.mark.parametrize("T", [37, 130])
def test_qwen35_stream_hidden_matches_transformers(tmp_path, T):
    transformers = pytest.importorskip("transformers")
    path = make_tiny_qwen35(tmp_path / "m")
    tokens = np.random.default_rng(0).integers(0, 512, size=(2, T)).astype(np.int32)
    ours = torch.from_numpy(stream_hidden(str(path), tokens, Quiet(), device="cpu")).double()
    hf = transformers.AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    hf.eval()
    with torch.no_grad():
        out = hf(torch.from_numpy(tokens.astype(np.int64)), output_hidden_states=True)
    ref = out.hidden_states[-1].double()   # after the final norm
    rel = float((ours - ref).norm() / ref.norm())
    assert rel < 1e-4, rel


def test_qwen35_wrapped_layout_and_norm_fixup(tmp_path):
    plain = make_tiny_qwen35(tmp_path / "plain")
    wrapped = make_tiny_qwen35(tmp_path / "wrapped", wrapped=True)
    ck = Checkpoint(wrapped)
    arch = get_arch(ck.config)
    assert arch.wrapped and arch.layer_prefix(0) == "model.language_model.layers.0."
    assert [arch.is_linear(i) for i in range(4)] == [True, False, True, False]
    # zero-centred norms come back as 1 + w; the DeltaNet's gated norm and other tensors untouched
    raw = ck._h(arch.final_norm_name).get_tensor(arch.final_norm_name).float()
    assert torch.equal(ck.get(arch.final_norm_name, torch.float32), raw + 1)
    n = arch.layer_prefix(0) + "linear_attn.norm.weight"
    assert torch.equal(ck.get(n, torch.float32), ck._h(n).get_tensor(n).float())
    tokens = np.random.default_rng(1).integers(0, 512, size=(1, 40)).astype(np.int32)
    a = stream_hidden(str(plain), tokens, Quiet(), device="cpu")
    b = stream_hidden(str(wrapped), tokens, Quiet(), device="cpu")
    assert np.array_equal(a, b)


@pytest.fixture(scope="module", params=[True, False], ids=["mixer-coded", "mixer-8bit"])
def compressed35(request, tmp_path_factory):
    """Tiny Qwen3.5 (multimodal-wrapper layout like the real 27B) through the full pipeline, variant A, with the
    token-mixer linears LittleBit-coded (default) or kept at 8-bit affine."""
    import snug.runs as R
    from snug.pipeline import CompressConfig, compress

    model = make_tiny_qwen35(tmp_path_factory.mktemp("tiny35"), wrapped=True)
    old = R.RUNS
    R.RUNS = tmp_path_factory.mktemp("runs35")
    try:
        cfg = CompressConfig(model=str(model), variant="A", calib_tokens=1024, seq_len=128, calib_source="random",
                             ft_steps=4, base_bits=0.0, ft_batch=256, code_mixer=request.param)
        assert compress(cfg, Quiet(json_mode=False), run_id="tiny35") == 0
        rd = R.RUNS / "tiny35"
        meta = json.loads((rd / "model" / "littlebit_nl.json").read_text())
        for l, lm in enumerate(meta["layers"]):
            want = (["qkv", "z", "out"] if l % 2 == 0 else ["q", "k", "v", "o"]) if request.param else []
            assert sorted(lm.get("mixer", {})) == sorted(want)
        if request.param:   # the allocator saw the mixer linears (one Fisher-allocated k each)
            alloc = json.loads((rd / "calib" / "alloc.json").read_text())["alloc"]
            assert {"0.0.qkv", "0.0.z", "0.0.out", "1.0.q", "1.0.o"} <= set(alloc)
        return rd
    finally:
        R.RUNS = old


def _kld(ref, rt):
    lr = ref - torch.logsumexp(ref, -1, keepdim=True)
    lt = rt - torch.logsumexp(rt, -1, keepdim=True)
    return float((lr.exp() * (lr - lt)).sum(-1).mean())


def test_qwen35_runtime_matches_dense_reference(compressed35):
    """MLX runtime (DeltaNet kernel, gated attention, trellis MLP) == dense torch decode of the packed model."""
    import mlx.core as mx

    from snug.reference import ReferenceModel
    from snug.runtime.model import LBNLModel

    ids = np.random.default_rng(1).integers(0, 500, size=(1, 70)).astype(np.int32)
    ref = ReferenceModel(compressed35 / "model").logits(ids)[0].double()
    model = LBNLModel(compressed35 / "model")
    assert [l["kind"] for l in model.layers] == ["linear", "full", "linear", "full"]
    rt = torch.from_numpy(np.array(model(mx.array(ids), model.new_cache())[0])).double()
    assert _kld(ref, rt) < 1e-3
    assert float((ref.argmax(-1) == rt.argmax(-1)).double().mean()) > 0.9


def test_qwen35_runtime_decode_matches_prefill(compressed35):
    """Token-by-token decode (conv tail, delta-rule state and KV carried in the caches) == one prefill; and a
    prefill split in two chunks == one prefill."""
    import mlx.core as mx

    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed35 / "model")
    ids = np.random.default_rng(0).integers(0, 500, size=20).astype(np.int32)
    lp = np.array(model(mx.array(ids[None]), model.new_cache())[0])
    caches = model.new_cache()
    ld = np.array(mx.stack([model(mx.array([[int(t)]]), caches)[0, 0] for t in ids]))
    assert np.abs(lp - ld).max() / np.abs(lp).max() < 2e-2
    assert (lp.argmax(-1) == ld.argmax(-1)).mean() > 0.9
    caches = model.new_cache()
    a = np.array(model(mx.array(ids[None, :13]), caches)[0])
    b = np.array(model(mx.array(ids[None, 13:]), caches)[0])
    ls = np.concatenate([a, b])
    assert np.abs(lp - ls).max() / np.abs(lp).max() < 2e-2
    assert caches[0].offset == 20 and caches[1].offset == 20


def _prefill_variants_match(model, ids):
    """Prompt chunking and per-stage evaluation change only the schedule, not the logits."""
    import mlx.core as mx

    model.PREFILL_CHUNK, model.PER_STAGE_EVAL = 0, False
    ref = np.array(model(ids, model.new_cache()))
    for chunk, staged, in_flight in [(0, True, 0), (0, True, 1), (16, True, 0), (9, False, 1), (9, True, 1)]:
        model.PREFILL_CHUNK, model.PER_STAGE_EVAL, model.STAGES_IN_FLIGHT = chunk, staged, in_flight
        caches = model.new_cache()
        out = np.array(model(ids, caches))
        err = np.abs(out - ref).max() / np.abs(ref).max()
        assert err < (1e-6 if chunk == 0 else 2e-2), (chunk, staged, in_flight, err)
        assert (out.argmax(-1) == ref.argmax(-1)).mean() > 0.9
        assert caches[0].offset == ids.shape[1]


def test_qwen35_prefill_chunks_and_stages(compressed35):
    import mlx.core as mx

    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed35 / "model")
    ids = mx.array(np.random.default_rng(1).integers(0, 500, size=(1, 40)).astype(np.int32))
    _prefill_variants_match(model, ids)


def test_low_memory_mode_settings(compressed35):
    from snug.runtime.model import LBNLModel

    lo = LBNLModel(compressed35 / "model", low_memory=True)
    assert lo._prefill_chunk() == 512 and lo._in_flight() == 0
    hi = LBNLModel(compressed35 / "model", low_memory=False)
    assert hi._prefill_chunk() == 2048 and hi._in_flight() == 1


def test_bit_budget_and_embed_head_bits(tmp_path):
    """--bits sets variant A's rate; --embed-bits / --head-bits are written, packed, and read by both decoders."""
    import mlx.core as mx

    import snug.runs as R
    from snug import affine
    from snug.pipeline import CompressConfig, compress
    from snug.plan import get_variant
    from snug.reference import ReferenceModel
    from snug.runtime.model import LBNLModel

    with pytest.raises(ValueError):
        get_variant("B", bits=2.5)
    with pytest.raises(ValueError):
        get_variant("A", bits=1.5)
    model = make_tiny_qwen35(tmp_path / "m", wrapped=True, intermediate_size=512)
    old = R.RUNS
    R.RUNS = tmp_path / "runs"
    try:
        kw = dict(model=str(model), variant="A", calib_tokens=1024, seq_len=128, calib_source="random", ft_steps=4,
                  base_bits=0.0, ft_batch=256)
        assert compress(CompressConfig(bits=2.25, embed_bits=4, head_bits=6, **kw), Quiet(json_mode=False),
                        run_id="lo") == 0
        assert compress(CompressConfig(**kw), Quiet(json_mode=False), run_id="std") == 0
        lo, std = R.RUNS / "lo" / "model", R.RUNS / "std" / "model"
        meta = json.loads((lo / "littlebit_nl.json").read_text())
        assert meta["embed"]["bits"] == 4 and meta["lm_head"]["bits"] == 6 and meta["other"]["bits"] == 8
        assert meta["config"]["bits"] == 2.25
        ks = lambda m: [v["k"][0] for lm in m["layers"] for sec in ("proj", "mixer") for v in lm.get(sec, {}).values()]
        k_lo, k_std = ks(meta), ks(json.loads((std / "littlebit_nl.json").read_text()))
        assert np.mean(k_lo) < np.mean(k_std) and min(k_lo) == 2
        from safetensors.numpy import load_file
        top = load_file(str(lo / "model.safetensors"))
        # packed widths: 4-bit embeddings hold 8 values per uint32, 6-bit lm_head ~5.3, 8-bit 4
        hid = top["model.embed_tokens.scales"].shape[1] * 64
        assert top["model.embed_tokens.weight"].shape[1] == hid * 4 // 32
        assert top["lm_head.weight"].shape[1] == hid * 6 // 32
        ids = np.random.default_rng(1).integers(0, 500, size=(1, 70)).astype(np.int32)
        ref = ReferenceModel(lo).logits(ids)[0].double()
        rt_model = LBNLModel(lo)
        assert rt_model.embed["bits"] == 4 and rt_model.lm_head["bits"] == 6
        rt = torch.from_numpy(np.array(rt_model(mx.array(ids), rt_model.new_cache())[0])).double()
        assert _kld(ref, rt) < 1e-3
    finally:
        R.RUNS = old


def test_resume_one_layer_per_process_matches_single_run(tmp_path):
    """--resume --max-layers 1 repeated until done packs the same model as one uninterrupted run."""
    import snug.runs as R
    from snug.pipeline import CompressConfig, compress

    model = make_tiny_qwen35(tmp_path / "m", wrapped=True)
    old = R.RUNS
    R.RUNS = tmp_path / "runs"
    try:
        kw = dict(model=str(model), variant="A", calib_tokens=1024, seq_len=128, calib_source="random", ft_steps=4,
                  base_bits=0.0, ft_batch=256)
        assert compress(CompressConfig(**kw), Quiet(json_mode=False), run_id="whole") == 0
        assert compress(CompressConfig(max_layers=1, **kw), Quiet(json_mode=False), run_id="steps") == 0
        for _ in range(10):
            if R.read_state(R.RUNS / "steps")["status"] == "done":
                break
            assert compress(CompressConfig(**kw), Quiet(json_mode=False), run_id="steps", resume=True, max_layers=1) == 0
        assert R.read_state(R.RUNS / "steps")["status"] == "done"
        from safetensors.numpy import load_file
        for l in range(4):
            a = load_file(str(R.RUNS / "whole" / "model" / f"layer_{l:03d}.safetensors"))
            b = load_file(str(R.RUNS / "steps" / "model" / f"layer_{l:03d}.safetensors"))
            assert a.keys() == b.keys()
            for k in a:
                assert np.array_equal(a[k], b[k]), (l, k)
    finally:
        R.RUNS = old
