"""Qwen3.8-Flash-Next (qwen4_exp) support: our torch forward (Qwen4ExpArch + Checkpoint) vs transformers' own
implementation on a tiny random model saved with save_pretrained (fused experts, n-gram table in 12 shards so a
lexicographic shard order would differ from the numeric one)."""
import json

import numpy as np
import pytest
import torch

from snug.arch import Qwen4ExpArch, get_arch
from snug.ckpt import Checkpoint

C = pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")
M = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

EOS = 7


def _tiny_config(**over):
    kw = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
              num_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, shared_expert_intermediate_size=32,
              vocab_size=300, hc_count=4, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=64,
              ngram_vocab_size_base=50, heads_per_ngram=4, split_ngram_parts=12, indexer_n_heads=8,
              indexer_kv_heads=1, indexer_budget=16, indexer_compress_ratio=4, indexer_head_dim=16,
              eos_token_id=EOS, bos_token_id=EOS, pad_token_id=None, max_position_embeddings=512,
              output_gate_type="sigmoid", mtp_num_hidden_layers=0,
              rope_parameters=dict(rope_type="default", rope_theta=1e6, partial_rotary_factor=0.25,
                                   mrope_interleaved=True, mrope_section=[2, 1, 1]),
              layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    kw.update(over)
    return C.Qwen4ExpTextConfig(**kw)


def _make(d, **over):
    torch.manual_seed(0)
    cfg = _tiny_config(**over)
    cfg._attn_implementation = "eager"
    m = M.Qwen4ExpForCausalLM(cfg).eval()
    with torch.no_grad():   # random init leaves many norms at 0 and gates at 0: perturb everything
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    m.save_pretrained(d)
    return m, d


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """8 indexer heads: exact ReLU-zero score ties between blocks are rare, so the selection is unambiguous."""
    return _make(tmp_path_factory.mktemp("q4tiny"))


@pytest.fixture(scope="module")
def tiny_ties(tmp_path_factory):
    """2 indexer heads: many blocks score exactly 0 (both heads negative), so topk ties occur."""
    return _make(tmp_path_factory.mktemp("q4ties"), indexer_n_heads=2)


def _ours(d, ids):
    ck = Checkpoint(d)
    arch = get_arch(ck.config)
    assert isinstance(arch, Qwen4ExpArch)
    T = ids.shape[1]
    cos, sin = arch.rope_cos_sin(T, "cpu")
    x = arch.embed_stream(ck.get(arch.embed_name, torch.float32)[ids])
    for l in range(arch.n_layers):
        x = arch.block_forward(arch.load_layer(ck, l, "cpu"), x, cos, sin, ids=ids)
    hfin = arch.final_hidden(arch.final_weights(ck, "cpu"), x)
    return hfin @ ck.get(arch.lm_head_name, torch.float32).T


def _ids(B, T, seed, eos_at=()):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(8, 300, (B, T), generator=g)
    for b, t in eos_at:
        ids[b, t] = EOS
    return ids


@pytest.mark.parametrize("T", [13, 19, 40])
def test_forward_matches_transformers(tiny, T):
    """T = 13 and 19: the QSA indexer selects everything (budget 16 + ratio 4 - 1 = 19); T = 40: it drops blocks."""
    m, d = tiny
    ids = _ids(2, T, T, eos_at=[(0, 5), (1, T - 3), (1, 6), (1, 7)])
    with torch.no_grad():
        ref = m(input_ids=ids).logits.float()
        out = _ours(d, ids)
    rel = float((out - ref).norm() / ref.norm())
    assert rel < 1e-4, rel


def test_checkpoint_layout(tiny):
    _, d = tiny
    ck = Checkpoint(d)
    arch = get_arch(ck.config)
    n_shards = sum(1 for k in ck.keys() if ".ngram_embedding.shard_" in k)
    assert n_shards == 12
    # zero-centred norms get the 1 added; the DeltaNet gated norm doesn't
    raw = json.loads((d / "config.json").read_text())
    assert raw["model_type"] == "qwen4_exp_text"
    assert arch.zero_centered(arch.layer_prefix(0) + "attn_hyper_connection.hc_norm.weight")
    assert arch.zero_centered(arch.layer_prefix(3) + "self_attn.indexer.k_layernorm.weight")
    assert not arch.zero_centered(arch.layer_prefix(0) + "linear_attn.norm.weight")
    lw = arch.load_layer(ck, 1, "cpu")
    assert lw["experts_gate"].shape == (9, 32, 64) and lw["experts_down"].shape == (9, 64, 32)
    assert lw["router"].shape == (9, 64)
    assert arch.stream_dim == 256 and arch.n_route_cols == 4


def test_ngram_lookup_matches_transformers(tiny):
    m, d = tiny
    ck = Checkpoint(d)
    arch = get_arch(ck.config)
    lw = arch.load_layer(ck, 1, "cpu")
    ids = _ids(2, 25, 3, eos_at=[(0, 0), (0, 9), (1, 24)])
    ple = m.model.layers[1].ple.ple_embedding
    with torch.no_grad():
        ref = ple(ids, None).float()
    ours = lw["ple.table"].lookup(arch.ngram_rows(lw, ids)).reshape(2, 25, -1)
    assert torch.equal(ours, ref)


def test_route_includes_shared_expert(tiny):
    _, d = tiny
    ck = Checkpoint(d)
    arch = get_arch(ck.config)
    lw = arch.load_layer(ck, 0, "cpu")
    x = torch.randn(5, 64)
    idx, w = arch.route(lw, x)
    assert idx.shape == (5, 4) and bool((idx[:, -1] == 8).all())
    assert torch.allclose(w[:, :3].sum(-1), torch.ones(5))
    assert torch.allclose(w[:, -1], torch.sigmoid(x @ lw["router"][8]))
    # moe() with the shared expert as expert 8 == routed MoE + sigmoid-gated shared MLP
    y = arch.moe(lw, x)
    g, u, dn = lw["experts_gate"], lw["experts_up"], lw["experts_down"]
    ref = torch.zeros(5, 64)
    for t in range(5):
        for j in range(4):
            e = int(idx[t, j])
            ref[t] += w[t, j] * ((torch.nn.functional.silu(g[e] @ x[t]) * (u[e] @ x[t])) @ dn[e].T)
    assert torch.allclose(y, ref, atol=1e-5)


def test_qsa_selection_matches_transformers_up_to_ties(tiny_ties):
    """Our indexer picks the same blocks as transformers' except between blocks with exactly equal scores."""
    m, d = tiny_ties
    ids = _ids(2, 40, 40, eos_at=[(0, 5), (1, 37), (1, 6), (1, 7)])
    cap = {}
    idx = m.model.layers[3].self_attn.indexer
    orig = idx.forward

    def fw(hidden_states, position_embeddings, attention_mask, cache=None, **k):
        out = orig(hidden_states, position_embeddings, attention_mask, cache)
        cap["x"], cap["mask"] = hidden_states.detach().float(), out.detach()
        return out

    idx.forward = fw
    try:
        with torch.no_grad():
            m(input_ids=ids)
    finally:
        idx.forward = orig
    ck = Checkpoint(d)
    arch = get_arch(ck.config)
    lw = arch.load_layer(ck, 3, "cpu")
    cos, sin = arch.rope_cos_sin(40, "cpu")
    ours, ref = arch.qsa_mask(lw, cap["x"], cos, sin)[:, 0], cap["mask"][:, 0]
    scores = arch.qsa_scores(lw, cap["x"], cos, sin)
    r, n_diff = arch.idx_ratio, 0
    for b, t in {(int(b), int(t)) for b, t, _ in (ours != ref).nonzero()}:
        n_diff += 1
        nb = (t + 1) // r
        pick = lambda mk: sorted(float(scores[b, t, j]) for j in range(nb) if bool(mk[b, t, j * r]))
        assert pick(ours) == pytest.approx(pick(ref), abs=1e-6), (b, t)
    assert int((ours == ref).float().mean() * 100) >= 90


@pytest.fixture(scope="module")
def compressed4(tiny, tmp_path_factory):
    """The tiny Flash-Next through the whole pipeline (Fisher allocation, mixer coding, MoE with the shared expert,
    n-gram layer, hyper-connections); T = 64 > 19, so calibration also exercises the QSA indexer."""
    import snug.runs as R
    from snug.events import Emitter
    from snug.pipeline import CompressConfig, compress

    class Quiet(Emitter):
        def _human(self, ev):
            pass

    _, d = tiny
    old = R.RUNS
    R.RUNS = tmp_path_factory.mktemp("runs4")
    try:
        cfg = CompressConfig(model=str(d), variant="A", calib_tokens=1024, seq_len=64, calib_source="random",
                             ft_steps=4, base_bits=0.0, ft_batch=256)
        assert compress(cfg, Quiet(json_mode=False), run_id="tiny4") == 0
        return R.RUNS / "tiny4"
    finally:
        R.RUNS = old


def test_pipeline_packs_flash_next(tiny, compressed4):
    from safetensors.numpy import load_file

    from snug.reference import ReferenceModel

    m, d = tiny
    md = compressed4 / "model"
    meta = json.loads((md / "littlebit_nl.json").read_text())
    assert meta["external_source"] == str(d.resolve())
    assert all(lm["num_experts"] == 9 for lm in meta["layers"])
    assert sorted(meta["layers"][3]["mixer"]) == ["k", "o", "q", "v"]
    W1 = load_file(str(md / "layer_001.safetensors"))
    assert W1["model.layers.1.ple.ple_embedding.layer_multipliers"].dtype == np.int64
    assert "model.layers.1.ple.key_proj.weight" in W1 and "model.layers.1.mlp.gate.weight" in W1
    assert W1["model.layers.1.mlp.gate.weight"].shape == (9, 64)
    top = load_file(str(md / "model.safetensors"))
    assert "model.hyper_connection_mixer.hc_norm.weight" in top
    # the packed model decodes and stays close to the original (3.1 b/w on a random tiny model: loose bounds)
    ids = _ids(1, 40, 5, eos_at=[(0, 9)])
    with torch.no_grad():
        ref = m(input_ids=ids).logits[0].float()
    out = ReferenceModel(md).logits(ids.numpy())[0]
    lr, lo = torch.log_softmax(ref, -1), torch.log_softmax(out, -1)
    kld = float((lr.exp() * (lr - lo)).sum(-1).mean())
    top1 = float((ref.argmax(-1) == out.argmax(-1)).float().mean())
    print(f"tiny flash-next packed: KLD {kld:.4f}, top-1 {top1:.1%}")
    assert kld < 0.2 and top1 > 0.6, (kld, top1)


def test_chunked_expert_hessians_match_unchunked(tiny, compressed4, tmp_path, monkeypatch):
    """Forcing the wide-layer path (gate/up Hessians in 4 expert chunks, in the sensitivity pass and the compressor)
    gives the same allocation and essentially the same packed model as the all-at-once path."""
    import snug.runs as R
    import snug.sensitivity as S
    from snug.events import Emitter
    from snug.pipeline import CompressConfig, Compressor, compress
    from snug.reference import ReferenceModel

    class Quiet(Emitter):
        def _human(self, ev):
            pass

    _, d = tiny
    budget = 9 * 64 * 64 * 4 // 3 - 1          # -> ceil(9 / 4) = 3 experts a chunk: 3 chunks (d = 64)
    monkeypatch.setattr(Compressor, "HGU_CHUNK_BYTES", budget)
    monkeypatch.setattr(S, "HGU_CHUNK_BYTES", budget)
    monkeypatch.setattr(R, "RUNS", tmp_path)
    cfg = CompressConfig(model=str(d), variant="A", calib_tokens=1024, seq_len=64, calib_source="random",
                         ft_steps=4, base_bits=0.0, ft_batch=256)
    assert compress(cfg, Quiet(json_mode=False), run_id="chunked") == 0
    a = json.loads((compressed4 / "calib" / "alloc.json").read_text())["alloc"]
    b = json.loads((tmp_path / "chunked" / "calib" / "alloc.json").read_text())["alloc"]
    assert a == b
    ev = [json.loads(x) for x in (tmp_path / "chunked" / "events.jsonl").read_text().splitlines()]
    assert any("chunk 3/3" in (e.get("message") or "") for e in ev)
    ids = _ids(1, 40, 6).numpy()
    la = ReferenceModel(compressed4 / "model").logits(ids)[0]
    lb_ = ReferenceModel(tmp_path / "chunked" / "model").logits(ids)[0]
    pa, pb = torch.log_softmax(la, -1), torch.log_softmax(lb_, -1)
    assert float((pa.exp() * (pa - pb)).sum(-1).mean()) < 1e-4


# ----------------------------------------------------------------------------- MLX runtime
mx = pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def tiny_f64(tmp_path_factory):
    """Expert width 64 (the runtime's trellis matmul needs output rows in multiples of 64, mm_supported) and DeltaNet
    head dims 32 (the fused DeltaNet decode kernels need multiples of 32, dn_fusable)."""
    return _make(tmp_path_factory.mktemp("q4f64"), moe_intermediate_size=64, shared_expert_intermediate_size=64,
                 linear_key_head_dim=32, linear_value_head_dim=32)


@pytest.fixture(scope="module")
def compressed4b(tiny_f64, tmp_path_factory):
    """Variant B: the coldest experts go to the SSD tier, so the runtime's SSD paths (decode, and the mixed prefill:
    RAM experts through the trellis matmul, SSD ones dequantised) run next to the shared expert."""
    import snug.runs as R
    from snug.events import Emitter
    from snug.pipeline import CompressConfig, compress

    class Quiet(Emitter):
        def _human(self, ev):
            pass

    _, d = tiny_f64
    old = R.RUNS
    R.RUNS = tmp_path_factory.mktemp("runs4b")
    try:
        cfg = CompressConfig(model=str(d), variant="B", calib_tokens=1024, seq_len=64, calib_source="random",
                             ft_steps=4, base_bits=0.0, ft_batch=256)
        assert compress(cfg, Quiet(json_mode=False), run_id="tiny4b") == 0
        return R.RUNS / "tiny4b"
    finally:
        R.RUNS = old


def _kld(ref, out):
    lr, lo = torch.log_softmax(ref.double(), -1), torch.log_softmax(out.double(), -1)
    return float((lr.exp() * (lr - lo)).sum(-1).mean())


def _rt_logits(model, ids, caches=None):
    caches = caches if caches is not None else model.new_cache()
    return torch.from_numpy(np.array(model(mx.array(ids), caches)[0]))


@pytest.mark.parametrize("which", ["A", "B"])
def test_runtime_matches_reference(compressed4, compressed4b, which):
    """MLX runtime logits == the dense torch decode of the packed model: hyper-connections, PLE n-grams across EOS,
    the shared expert, SSD-tier experts (B), and T = 40 > 19, so the QSA indexer drops blocks."""
    from snug.reference import ReferenceModel
    from snug.runtime.model import LBNLModel

    md = (compressed4 if which == "A" else compressed4b) / "model"
    ids = _ids(1, 40, 11, eos_at=[(0, 9), (0, 10), (0, 30)]).numpy().astype(np.int32)
    ref = ReferenceModel(md).logits(ids)[0]
    model = LBNLModel(md)
    if which == "B":
        assert model.ssd is not None and all(l["has_ssd"] for l in model.layers)
        assert all(model._prefill_fusable(l, ssd_ok=True) for l in model.layers)
        calls = []
        orig = model._mlp_prefill_mixed
        model._mlp_prefill_mixed = lambda lyr, xn: calls.append(1) or orig(lyr, xn)
    out = _rt_logits(model, ids)
    if which == "B":
        assert len(calls) == len(model.layers)
    kld = _kld(ref, out)
    assert kld < 1e-4, kld
    # per position: fp16 rounding everywhere, plus the odd near-tie routing flip (a top-k gap of ~1e-4 at the last
    # layer moves one token's logits by a few %)
    rel = ((out - ref).abs().amax(-1) / ref.abs().max()).numpy()
    assert np.quantile(rel, 0.9) < 2e-3 and rel.max() < 0.1, rel
    assert float((ref.argmax(-1) == out.argmax(-1)).double().mean()) > 0.95


def test_runtime_qsa_engages(compressed4):
    """Past budget + ratio - 1 tokens the indexer mask is not plain causal (so the test above covers QSA)."""
    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed4 / "model")
    li = next(i for i, l in enumerate(model.layers) if "idx_qk" in l)
    caches = model.new_cache()
    x = mx.random.normal((1, 40, model.arch.hidden)).astype(mx.float16)
    mask = model._qsa_mask(model.layers[li], x, caches[li])
    assert mask is not None and mask.shape == (1, 1, 40, 40)
    m = np.array(mask[0, 0])
    causal = np.tril(np.ones((40, 40), bool))
    assert not (m & ~causal).any()                      # never attends ahead
    assert m[:19].sum() == causal[:19].sum()            # early queries see everything
    assert (m.sum(1)[20:] <= 16 + 3).all()              # later ones: 4 blocks of 4 + the incomplete tail
    assert np.array(caches[li].idx_pooled).shape == (10, model.arch.idx_dim)


@pytest.mark.parametrize("which", ["A", "B"])
def test_runtime_decode_and_chunks_match_prefill(compressed4, compressed4b, which):
    """Prompt in chunks, then token-by-token decode across an EOS and past the QSA threshold == one prefill pass
    (PLE context and conv tail, QSA indexer keys, DeltaNet and KV caches all carried over)."""
    from snug.runtime.model import LBNLModel

    md = (compressed4 if which == "A" else compressed4b) / "model"
    model = LBNLModel(md)
    ids = _ids(1, 36, 12, eos_at=[(0, 7), (0, 21)]).numpy().astype(np.int32)
    full = _rt_logits(model, ids)
    model.PREFILL_CHUNK = 6
    caches = model.new_cache()
    pre = _rt_logits(model, ids[:, :14], caches)
    steps = [model(mx.array(ids[:, t : t + 1]), caches)[0, 0] for t in range(14, 36)]
    out = torch.cat([pre, torch.from_numpy(np.array(mx.stack(steps)))])
    assert caches[0].offset == 36
    if which == "B":     # the decode steps guessed the next layers' SSD-tier experts and read them ahead
        assert model.ssd.prefetched > 0 and model.ssd.prefetch_used > 0
    rel = float((out - full).abs().max() / full.abs().max())
    assert rel < 2e-2, rel
    assert _kld(full, out) < 1e-3
    assert float((full.argmax(-1) == out.argmax(-1)).double().mean()) > 0.9


def test_runtime_ngram_rows_match_arch(tiny, compressed4):
    """The runtime's carried-context n-gram hashing == arch.ngram_rows on the whole sequence, fed in pieces."""
    from snug.runtime.model import LBNLModel, PLEState

    _, d = tiny
    ck = Checkpoint(d)
    arch = get_arch(ck.config)
    lw = arch.load_layer(ck, 1, "cpu")
    ids = _ids(1, 30, 4, eos_at=[(0, 0), (0, 5), (0, 6), (0, 29)])
    ref = arch.ngram_rows(lw, ids)[0].numpy()
    model = LBNLModel(compressed4 / "model")
    st = PLEState(arch.ngram_size - 1, arch.eos, 9, arch.stream_dim)
    p = model.layers[1]["ple"]
    out = np.concatenate([model._ngram_rows(p, st, ids[0, a:b].numpy()) for a, b in
                          [(0, 1), (1, 6), (6, 7), (7, 8), (8, 20), (20, 30)]])
    assert np.array_equal(out, ref)


def test_runtime_affine_mixer(tiny, compressed4, tmp_path):
    """snug add-mixer: the token mixers re-quantised as MLX affine from the original replace the coded ones (which
    are then never loaded), and the model stays as close to the original as the coded build."""
    import shutil

    from snug.runtime import mixer_affine
    from snug.runtime.model import LBNLModel

    m, d = tiny
    md = tmp_path / "model"
    shutil.copytree(compressed4 / "model", md)
    mixer_affine.pack(d, md, bits=8)
    ids = _ids(1, 40, 13, eos_at=[(0, 9)])
    with torch.no_grad():
        ref = m(input_ids=ids).logits[0].float()
    coded = _rt_logits(LBNLModel(compressed4 / "model"), ids.numpy().astype(np.int32))
    model = LBNLModel(md)
    assert model.mix_aff is not None
    assert all(l["mix_in"]["kind"] == "aff" and l["mix_out"]["kind"] == "aff" for l in model.layers)
    assert not any(k.endswith(".codes") and ("linear_attn" in k or "self_attn" in k) for k in model.W)
    out = _rt_logits(model, ids.numpy().astype(np.int32))
    k_aff, k_coded = _kld(ref, out), _kld(ref, coded)
    print(f"tiny flash-next vs original: coded mixers KLD {k_coded:.4f}, 8-bit affine mixers {k_aff:.4f}")
    assert k_aff < 1.5 * k_coded + 0.01, (k_aff, k_coded)
    # decode == prefill with the affine mixers too
    caches = model.new_cache()
    steps = [model(mx.array(ids[:, t : t + 1].numpy().astype(np.int32)), caches)[0, 0] for t in range(40)]
    dec = torch.from_numpy(np.array(mx.stack(steps)))
    assert _kld(out, dec) < 1e-3


@pytest.mark.parametrize("which", ["A", "B"])
def test_runtime_fused_decode_matches_stepwise(compressed4, compressed4b, which):
    """Flash-Next fused decode (hc_moe_pre + gathered experts + moe_post; dn_pre / dn_post with the sigmoid gate; QSA in
    the fused attention path) == the step-by-step ops path, through a prompt, an EOS and past the QSA threshold."""
    from snug.runtime.model import LBNLModel

    md = (compressed4 if which == "A" else compressed4b) / "model"
    model = LBNLModel(md)
    assert all(l["hc_fused"] for l in model.layers)
    # tiny A's DeltaNet heads (16) are too small for dn_pre / dn_post; B's (32) take the fused path
    assert all(l["mix_fused"] for l in model.layers) if which == "B" else model.layers[3]["mix_fused"]
    ids = _ids(1, 36, 14, eos_at=[(0, 9), (0, 20)]).numpy().astype(np.int32)

    def run(fused):
        model.FUSED_DECODE = fused
        caches = model.new_cache()
        out = [model(mx.array(ids[:, :6]), caches)[0, -1]]
        out += [model(mx.array(ids[:, t : t + 1]), caches)[0, 0] for t in range(6, 36)]
        return torch.from_numpy(np.array(mx.stack(out)))

    a, b = run(True), run(False)
    rel = float((a - b).abs().max() / b.abs().max())
    assert rel < 1e-2, rel
    assert _kld(b, a) < 1e-4


def test_runtime_ram_only_routing(compressed4b):
    """RAM_ONLY: SSD-tier experts are never picked (no SSD reads), and prefill, step-by-step decode and fused decode
    agree with each other."""
    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed4b / "model")
    model.RAM_ONLY = True
    ids = _ids(1, 30, 15, eos_at=[(0, 8)]).numpy().astype(np.int32)
    full = _rt_logits(model, ids)
    outs = {}
    for fused in (True, False):
        model.FUSED_DECODE = fused
        caches = model.new_cache()
        outs[fused] = torch.from_numpy(np.array(mx.stack([model(mx.array(ids[:, t : t + 1]), caches)[0, 0]
                                                          for t in range(30)])))
    assert model.ssd.hits + model.ssd.misses == 0
    for o in outs.values():
        assert _kld(full, o) < 1e-3
    model.RAM_ONLY = False
    assert _kld(_rt_logits(model, ids), full) > 1e-6          # it does change the model


def test_runtime_all_ram_same_output(compressed4b):
    """ALL_RAM: the SSD-tier experts are loaded into the RAM groups; prefill and fused / stepwise decode give the
    SSD-tier model's output, with no SSD tier left."""
    from snug.runtime.model import LBNLModel

    ids = _ids(1, 30, 15, eos_at=[(0, 8)]).numpy().astype(np.int32)
    ref_model = LBNLModel(compressed4b / "model")
    assert any(l.get("has_ssd") for l in ref_model.layers)
    ref = _rt_logits(ref_model, ids)
    del ref_model
    LBNLModel.ALL_RAM = True
    try:
        model = LBNLModel(compressed4b / "model")
    finally:
        LBNLModel.ALL_RAM = False
    assert model.ssd is None and not any(l.get("has_ssd") for l in model.layers)
    assert _kld(ref, _rt_logits(model, ids)) < 1e-5
    for fused in (True, False):
        model.FUSED_DECODE = fused
        caches = model.new_cache()
        out = torch.from_numpy(np.array(mx.stack([model(mx.array(ids[:, t : t + 1]), caches)[0, 0]
                                                  for t in range(30)])))
        assert _kld(ref, out) < 1e-3


# ----------------------------------------------------------------------------- Flash-Next MTP head + speculative decoding
def _random_hc_mtp_source(src_model, dst, seed=0):
    """A checkpoint dir holding only random Flash-Next mtp.* tensors for a tiny model (its config.json)."""
    from safetensors.torch import save_file

    cfg = json.loads((src_model / "config.json").read_text())
    c = cfg.get("text_config", cfg)
    d, f, H, KV, hd = c["hidden_size"], c["moe_intermediate_size"], c["num_attention_heads"], \
        c["num_key_value_heads"], c["head_dim"]
    E, hc, rk = c["num_experts"], c["hc_count"], c["hc_lowrank"]
    sd = hc * d
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.05: (torch.randn(*s, generator=g) * sc).to(torch.bfloat16)
    p = "mtp.layers.0."
    T = {"mtp.fc_embedding.weight": r(d, d, sc=0.1), "mtp.fc_hidden.weight": r(d, d, sc=0.1),
         p + "self_attn.q_proj.weight": r(2 * H * hd, d), p + "self_attn.k_proj.weight": r(KV * hd, d),
         p + "self_attn.v_proj.weight": r(KV * hd, d), p + "self_attn.o_proj.weight": r(d, H * hd),
         p + "mlp.experts.gate_up_proj": r(E, 2 * f, d), p + "mlp.experts.down_proj": r(E, d, f),
         p + "mlp.gate.weight": r(E, d), p + "mlp.shared_expert_gate.weight": r(1, d),
         p + "mlp.shared_expert.gate_proj.weight": r(f, d), p + "mlp.shared_expert.up_proj.weight": r(f, d),
         p + "mlp.shared_expert.down_proj.weight": r(d, f)}
    for cn, inject in ((p + "attn_hyper_connection", True), (p + "mlp_hyper_connection", True),
                       ("mtp.hyper_connection_mixer", False)):
        T[cn + ".hc_norm.weight"] = r(sd, sc=0.2)
        T[cn + ".input_mix_weight_down.weight"] = r(rk, sd, sc=0.1)
        T[cn + ".input_mix_weight_up.weight"] = r(sd, rk, sc=0.1)
        if inject:
            T[cn + ".block_inject_weight.weight"] = r(hc, sd, sc=0.1)
    for n, size in (("pre_fc_norm_embedding", d), ("pre_fc_norm_hidden", sd), ("layers.0.self_attn.q_norm", hd),
                    ("layers.0.self_attn.k_norm", hd)):
        T[f"mtp.{n}.weight"] = r(size, sc=0.2)        # zero-centred: the model uses 1 + w
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text(json.dumps(cfg))
    save_file(T, str(dst / "model.safetensors"))
    return dst, T


@pytest.fixture(params=["A", "B"])
def hc_mtp_model(request, compressed4, compressed4b, tmp_path):
    import shutil
    from pathlib import Path

    from snug.runtime import mtp
    from snug.runtime.model import LBNLModel

    src_run = compressed4 if request.param == "A" else compressed4b
    md = tmp_path / "model"
    shutil.copytree(src_run / "model", md)
    src = json.loads((md / "littlebit_nl.json").read_text())["source_model"]
    msrc, T = _random_hc_mtp_source(Path(src), tmp_path / "mtp_src")
    p = mtp.pack(msrc, md, bits=8)
    W = mx.load(str(p))
    assert W["layers.0.mlp.experts.gate_up.weight"].shape[0] == W["layers.0.mlp.router.weight"].shape[0]   # + shared
    assert np.allclose(np.array(W["pre_fc_norm_hidden.weight"], np.float32),
                       T["mtp.pre_fc_norm_hidden.weight"].float().numpy() + 1, atol=1e-2)
    model = LBNLModel(md, mtp=True)
    assert type(model.mtp).__name__ == "HCMTPHead"
    return model


def _greedy(model, prompt, n):
    from snug.runtime.generate import generate

    return [t for t, _ in generate(model, prompt, n, 0.0)]


def test_hc_rewind_matches_shorter_pass(hc_mtp_model):
    """Flash-Next caches (DeltaNet, KV + QSA keys, PLE n-gram context and conv tail): a tracked 3-token pass rewound
    to `keep` tokens == a keep-token pass, past the QSA threshold (19 tokens here) and across an EOS."""
    model = hc_mtp_model
    model.MULTI_TOKEN_MV = False      # exact path comparison (the fp16-input multi-token kernel is tested elsewhere)
    prompt = _ids(1, 24, 21, eos_at=[(0, 23)]).numpy().astype(np.int32)[0]
    nxt = np.array([EOS, 40, 41], np.int32)
    import copy

    for keep in (1, 2):
        # one prompt pass, cloned: two identical passes can differ by atomic-add rounding (prefill scatter-adds)
        ca = model.new_cache()
        model.hidden(mx.array(prompt[None]), ca)
        for x in ca:
            if hasattr(x, "track"):
                x.track = True
            if getattr(x, "ple", None) is not None:
                x.ple.track = True
        cb = []
        for x in ca:
            y = copy.copy(x)
            for name in ("keys", "values"):          # written in place by KVCache.update: give the clone its own
                if getattr(x, name, None) is not None:
                    setattr(y, name, mx.array(getattr(x, name)))
            if getattr(x, "ple", None) is not None:
                y.ple = copy.copy(x.ple)
                y.ple.ctx = x.ple.ctx.copy()
            cb.append(y)
        model.hidden(mx.array(nxt[None]), ca)
        model.rewind(ca, keep)
        model.hidden(mx.array(nxt[None, :keep]), cb)       # 1-3 token passes all take the same fused per-token ops
        for x, y in zip(ca, cb):
            assert x.offset == y.offset == len(prompt) + keep
            for name in ("conv", "state", "idx_tail", "idx_pooled"):
                u, v = getattr(x, name, None), getattr(y, name, None)
                if v is not None:
                    u, v = np.array(u), np.array(v)
                    assert u.shape == v.shape, name
                    assert np.abs(u - v).max() <= 1e-4 * max(1e-6, np.abs(v).max()), name
            if getattr(y, "ple", None) is not None:
                assert np.array_equal(x.ple.ctx, y.ple.ctx)
                assert np.abs(np.array(x.ple.conv) - np.array(y.ple.conv)).max() < 1e-5
        t = mx.array([[45, 46]], dtype=mx.int32)
        la, lb = np.array(model(t, ca)), np.array(model(t, cb))
        assert np.abs(la - lb).max() < 1e-3 * np.abs(lb).max()


@pytest.mark.parametrize("k", [1, 2])
def test_hc_spec_greedy_matches_plain(hc_mtp_model, k):
    """Speculative greedy decoding with the (random) Flash-Next MTP head == plain greedy decoding; the prompt is long
    enough to cross the QSA threshold and is fed in chunks (the MTP head reads the chunks' streams)."""
    from snug.runtime.generate import generate_spec

    model = hc_mtp_model
    model.PREFILL_CHUNK = 8
    prompt = [int(t) for t in _ids(1, 22, 22, eos_at=[(0, 6)])[0]]
    ref = _greedy(model, prompt, 16)
    st = {}
    out = [t for t, _ in generate_spec(model, prompt, 16, 0.0, k=k, stats=st)]
    assert len(out) == 16 and st["rounds"] > 0
    assert out == ref


class _HCOracle:
    """Drafts the reference continuation, wrong at every third position (partial acceptance)."""

    def __init__(self, ref, P):
        self.ref, self.P, self.seq = ref, P, 0

    def feed(self, tokens, hidden):
        self.seq += len(tokens)

    def propose(self, k):
        j = self.seq - (self.P - 1)
        d = [(self.ref[j + i] + ((j + i) % 3 == 2)) % 300 if j + i < len(self.ref) else 0 for i in range(k)]
        return mx.array(np.array(d, np.int32))


def test_hc_spec_partial_acceptance(hc_mtp_model):
    from snug.runtime.generate import generate_spec

    model = hc_mtp_model
    prompt = [int(t) for t in _ids(1, 12, 23)[0]]
    ref = _greedy(model, prompt, 20)
    st = {}
    out = [t for t, _ in generate_spec(model, prompt, 20, 0.0, k=2, drafter=_HCOracle(ref, len(prompt)), stats=st)]
    assert st["accepted"] > st["rounds"] // 2 and st["accepted"] < st["drafted"]
    assert out == ref


@pytest.mark.parametrize("T", [2, 3])
def test_fused_multi_token_pass_matches_stepwise(compressed4b, T):
    """The fused 2-3 token pass (batched hc_moe_pre over all pairs, per-token fused DeltaNet, SSD-tier picks) == the
    step-by-step multi-token path, after a prompt that crosses the QSA threshold."""
    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed4b / "model")
    prompt = _ids(1, 22, 31, eos_at=[(0, 5)]).numpy().astype(np.int32)
    nxt = np.array([[60, EOS, 61][:T]], np.int32)
    out = {}
    for fused in (True, False):
        model.FUSED_DECODE = fused
        c = model.new_cache()
        model.hidden(mx.array(prompt), c)
        out[fused] = torch.from_numpy(np.array(model(mx.array(nxt), c)[0]))
    assert _kld(out[False], out[True]) < 1e-4
    rel = ((out[True] - out[False]).abs().amax(-1) / out[False].abs().max()).numpy()
    assert rel.max() < 1e-2, rel


def test_runtime_deq_mm_prefill_matches_trellis_mm(compressed4, compressed4b):
    """DEQ_MM_TOKENS: long prefill chunks decode the mixer projections and the shared expert once and use MLX
    matmuls; same logits as lbnl_mm (A: all RAM; B with ALL_RAM), and the paths are actually taken."""
    from snug.runtime.model import LBNLModel

    ids = _ids(1, 40, 21, eos_at=[(0, 12)]).numpy().astype(np.int32)
    for md, all_ram in ((compressed4, False), (compressed4b, True)):
        LBNLModel.ALL_RAM = all_ram
        try:
            model = LBNLModel(md / "model")
        finally:
            LBNLModel.ALL_RAM = False
        model.DEQ_MM_TOKENS = 0
        ref = _rt_logits(model, ids)
        model.DEQ_MM_TOKENS = 16
        calls = []
        orig = model._deq_mm
        model._deq_mm = lambda *a: calls.append(a[1]["m"]) or orig(*a)
        out = _rt_logits(model, ids)
        assert len(calls) > 3 * len(model.layers), len(calls)
        assert _kld(ref, out) < 1e-6
        assert float((ref.argmax(-1) == out.argmax(-1)).double().mean()) == 1.0



def test_ngram_q6_roundtrip_and_runtime(compressed4, tmp_path):
    """snug ngram-q6: quantize / dequantize error ~2% of the row RMS; convert() in small blocks that cross the
    table's shards (and resumes after an interruption) == quantize() of the whole table; the runtime then reads
    the 6-bit copy, with logits close to the BF16 table's, and NGRAM_Q6 = False goes back to the original."""
    import json, shutil
    from snug import ngram_q6
    from snug.arch import NgramTable
    from snug.runtime.model import LBNLModel

    md = tmp_path / "model"
    shutil.copytree(compressed4 / "model", md)
    meta = json.loads((md / "littlebit_nl.json").read_text())
    ck = Checkpoint(meta["external_source"])
    arch = get_arch(ck.config)
    table = NgramTable(ck, arch.layer_prefix(next(iter(arch.ple_layers))) + "ple.ple_embedding.")
    N = int(table.starts[-1])
    x = table.lookup_range(0, N)
    assert np.array_equal(x, table.lookup_np(np.arange(N)))
    q = ngram_q6.quantize(x)
    y = ngram_q6.dequantize(q, table.dim)
    rel = np.sqrt(((y - x) ** 2).mean() / (x ** 2).mean())
    assert rel < 0.03, rel
    # an interrupted conversion (first block only) resumes
    br = max(1, N // 5 + 3)
    calls = []
    def stop_after_one(m):
        calls.append(m)
    orig_q = ngram_q6.quantize
    try:
        n_calls = [0]
        def q_once(a):
            n_calls[0] += 1
            if n_calls[0] > 1:
                raise KeyboardInterrupt
            return orig_q(a)
        ngram_q6.quantize = q_once
        with pytest.raises(KeyboardInterrupt):
            ngram_q6.convert(table, md, block_rows=br, log=stop_after_one)
    finally:
        ngram_q6.quantize = orig_q
    ngram_q6.convert(table, md, block_rows=br, log=lambda m: None)
    assert json.loads((md / ngram_q6.META).read_text())["complete"]
    assert np.array_equal(np.load(md / ngram_q6.FILE), q)

    ids = _ids(1, 30, 9, eos_at=[(0, 11)]).numpy().astype(np.int32)
    m = LBNLModel(md)
    tq = m._ngram_table()
    assert isinstance(tq, ngram_q6.NgramTableQ6)
    rows = np.random.default_rng(1).integers(0, N, size=(7, 3))
    assert np.array_equal(tq.lookup_np(rows), y[rows])
    out_q = torch.from_numpy(np.array(m(mx.array(ids), m.new_cache())[0]))
    m2 = LBNLModel(md)
    m2.NGRAM_Q6 = False
    assert isinstance(m2._ngram_table(), NgramTable)
    out_b = torch.from_numpy(np.array(m2(mx.array(ids), m2.new_cache())[0]))
    assert _kld(out_b, out_q) < 1e-3


def test_runtime_ablation_removes_direction(compressed4):
    """set_ablation: every hc stream has no component along the removed directions after the last block (prefill
    and fused decode), alpha 0 / None leave the output unchanged, and the capture hook returns one stream state
    per block."""
    from snug.runtime.model import LBNLModel

    m = LBNLModel(compressed4 / "model")
    n, d = m.hc, m.arch.hidden
    ids = _ids(1, 20, 4).numpy().astype(np.int32)
    ref = _rt_logits(m, ids)
    rng = np.random.default_rng(3)
    R = rng.standard_normal((2, d))
    m.set_ablation(R)
    out = _rt_logits(m, ids)
    q, _ = np.linalg.qr(R.T)
    s = np.array(m._stream).reshape(-1, n, d)
    assert np.abs(s @ q).max() < 1e-3 * np.abs(s).max()
    assert _kld(ref, out) > 0
    caches = m.new_cache()
    for t in range(ids.shape[1]):                      # fused decode path
        m(mx.array(ids[:, t : t + 1]), caches)
        s = np.array(m._stream).reshape(-1, n, d)
        assert np.abs(s @ q).max() < 1e-3 * np.abs(s).max()
    Rs = rng.standard_normal((n, 2, d))                   # per-stream directions
    m.set_ablation(Rs)
    _rt_logits(m, ids)
    s = np.array(m._stream).reshape(-1, n, d)
    for j in range(n):
        qj, _ = np.linalg.qr(Rs[j].T)
        assert np.abs(s[:, j] @ qj).max() < 1e-3 * np.abs(s).max()
    m.set_ablation(R, alpha=0.0)
    assert _kld(ref, _rt_logits(m, ids)) < 1e-9
    m.set_ablation(None)
    assert _kld(ref, _rt_logits(m, ids)) < 1e-9

    class Cap(list):
        pos = -1
    cap = Cap()
    m._capture = cap
    _rt_logits(m, ids)
    m._capture = None
    assert len(cap) == len(m.layers) and cap[0].shape == (n * d,)


def test_affine_ngram_table(tmp_path):
    """A table read from an MLX affine pack: 4-bit rows in shards whose names don't sort numerically."""
    from snug.affine import dequantize_np
    from snug.arch import NgramTableAffine

    rng = np.random.default_rng(0)
    t, want = {}, []
    for i in range(12):
        w = rng.integers(0, 2**32, (5, 16), dtype=np.uint32)
        sc, bi = (torch.from_numpy(rng.normal(size=(5, 4)).astype(np.float32)).bfloat16() for _ in range(2))
        want.append(dequantize_np(w, sc.float().numpy(), bi.float().numpy(), 32, 4))
        p = f"model.layers.1.ple.ple_embedding.ngram_embedding.shards.{i}."
        t |= {p + "weight": torch.from_numpy(w), p + "scales": sc, p + "biases": bi}
    from safetensors.torch import save_file as save_torch

    save_torch(t, tmp_path / NgramTableAffine.FILE)
    tab, want = NgramTableAffine(tmp_path / NgramTableAffine.FILE, 128), np.concatenate(want)
    rows = np.array([[0, 59, 11], [10, 4, 54]])
    assert np.allclose(tab.lookup_np(rows), want[rows], atol=1e-5)
    assert np.allclose(tab.lookup_range(3, 22), want[3:22], atol=1e-5)


def test_qwen4_moe_is_the_same_layout():
    c = _tiny_config().to_dict()
    for mt in ("qwen4_moe", "qwen4_moe_text"):
        a = get_arch({**c, "model_type": mt})
        assert isinstance(a, Qwen4ExpArch) and a.n_routed == 8
