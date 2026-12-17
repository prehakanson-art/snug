"""End-to-end on a tiny random-weight Qwen3-MoE: compress (with pause + resume), runtime, eval plumbing."""
import json

import mlx.core as mx
import numpy as np
import pytest
import torch

from snug import runs
from snug.events import Emitter
from snug.pipeline import CompressConfig, compress


class Capture(Emitter):
    def __init__(self):
        super().__init__(json_mode=False)
        self.events = []

    def emit(self, type_, **fields):
        self.events.append(dict(type=type_, **fields))
        return super().emit(type_, **fields)

    def _human(self, ev):
        pass


def _cfg(model, **kw):
    base = dict(model=str(model), variant="B", calib_tokens=1024, seq_len=128, calib_source="random", ft_steps=4, base_bits=1.0,
                ft_batch=256)
    base.update(kw)
    return CompressConfig(**base)


@pytest.fixture(scope="module")
def compressed(tiny_moe, tmp_path_factory):
    import snug.runs as R

    old = R.RUNS
    R.RUNS = tmp_path_factory.mktemp("runs")
    try:
        em = Capture()
        # 1) pause before the first layer -> clean paused state at layer 0
        rid = "tiny-run"
        rd = R.RUNS / rid
        rd.mkdir(parents=True)
        (rd / "PAUSE").write_text("x")
        # PAUSE written before start is cleared by compress(); emulate a pause after layer 0 via max_layers
        assert compress(_cfg(tiny_moe, max_layers=1), em, run_id=rid) == 0
        st = R.read_state(rd)
        assert st["status"] == "paused" and st["layers_done"] == 1
        assert any(e["type"] == "paused" for e in em.events)
        # 2) PAUSE file honoured at the next layer boundary on resume
        R.request_pause(rd)
        em2 = Capture()
        # the resume clears a stale PAUSE at start, so request it from the progress callback instead
        orig_emit = em2.emit

        def emit_and_pause(type_, **f):
            if type_ == "stage" and f.get("stage") == "finetune_layer":
                R.request_pause(rd)
            return orig_emit(type_, **f)

        em2.emit = emit_and_pause
        assert compress(_cfg(tiny_moe), em2, run_id=rid, resume=True) == 0
        st = R.read_state(rd)
        assert st["status"] == "paused" and st["layers_done"] == 1  # layer 1 interrupted, not counted
        p = [e for e in em2.events if e["type"] == "paused"][-1]
        assert p["layer"] == 1
        # 3) resume to completion
        em3 = Capture()
        assert compress(_cfg(tiny_moe), em3, run_id=rid, resume=True) == 0
        st = R.read_state(rd)
        assert st["status"] == "done" and st["layers_done"] == 2
        types = [e["type"] for e in em3.events]
        assert "run_done" in types and types.count("layer_done") == 1
        yield rd, em3
    finally:
        R.RUNS = old


def _compress_ram(model, tmp_path_factory, name):
    """Variant A (every expert in RAM), no binary base (the production default) -> fused decode + lbnl_mm prefill."""
    import snug.runs as R

    old = R.RUNS
    R.RUNS = tmp_path_factory.mktemp("runs_" + name)
    try:
        assert compress(_cfg(model, variant="A", base_bits=0.0), Capture(), run_id=name) == 0
        return R.RUNS / name
    finally:
        R.RUNS = old


@pytest.fixture(scope="module")
def compressed_ram(tiny_moe, tmp_path_factory):
    return _compress_ram(tiny_moe, tmp_path_factory, "tiny-ram")


@pytest.fixture(scope="module")
def compressed_dense(tmp_path_factory):
    from conftest import make_tiny_model

    model = make_tiny_model(tmp_path_factory.mktemp("tiny_dense"), moe=False, vocab_size=151936)
    return _compress_ram(model, tmp_path_factory, "tiny-dense")


def test_run_layout(compressed):
    rd, em = compressed
    md = rd / "model"
    meta = json.loads((md / "littlebit_nl.json").read_text())
    assert meta["format"] == "littlebit-nl" and len(meta["layers"]) == 2
    assert (md / "config.json").exists() and (md / "model.safetensors").exists()
    # variant B: coldest 20% of experts in the SSD tier file
    assert (md / "ssd_tier.safetensors").exists()
    for lm in meta["layers"]:
        assert sum(1 for t in lm["tier"] if t == "ssd") == round(0.2 * lm["num_experts"])
    ev = [json.loads(l) for l in (rd / "events.jsonl").read_text().splitlines()]
    assert ev[0]["type"] == "run_started" and all("ts" in e for e in ev)
    ld = [e for e in ev if e["type"] == "layer_done"]
    assert {e["layer"] for e in ld} == {0, 1}
    for e in ld:
        for key in ("seconds", "bits_avg", "recon_error_before", "recon_error_after", "bytes"):
            assert key in e
        assert 0.0 < e["route_overlap"] <= 1.0


def test_runtime_matches_dense_reference(compressed):
    """MLX/Metal runtime logits == plain numpy/torch decode of the packed format (MoE + base + SSD tier)."""
    import torch

    from snug.reference import ReferenceModel
    from snug.runtime.model import LBNLModel

    rd, _ = compressed
    ids = np.random.default_rng(1).integers(0, 500, size=(1, 24)).astype(np.int32)
    ref = ReferenceModel(rd / "model").logits(ids)[0].double()
    model = LBNLModel(rd / "model")
    rt = torch.from_numpy(np.array(model(mx.array(ids), model.new_cache())[0])).double()
    lr = ref - torch.logsumexp(ref, -1, keepdim=True)
    lt = rt - torch.logsumexp(rt, -1, keepdim=True)
    kld = float((lr.exp() * (lr - lt)).sum(-1).mean())
    assert kld < 1e-3, kld
    assert float((ref.argmax(-1) == rt.argmax(-1)).double().mean()) > 0.9


def test_runtime_decode_matches_prefill(compressed):
    from snug.runtime.model import LBNLModel

    rd, _ = compressed
    model = LBNLModel(rd / "model")
    ids = np.random.default_rng(0).integers(0, 1000, size=12).astype(np.int32)
    # prefill all at once
    lp = model(mx.array(ids[None]), model.new_cache())[0]
    # token-by-token decode (exercises the gathered-expert Metal kernels + SSD tier)
    caches = model.new_cache()
    outs = []
    for t in ids:
        outs.append(model(mx.array([[int(t)]]), caches)[0, 0])
    ld = mx.stack(outs)
    lp, ld = np.array(lp), np.array(ld)
    rel = np.abs(lp - ld).max() / np.abs(lp).max()
    assert rel < 2e-2, rel
    assert (lp.argmax(-1) == ld.argmax(-1)).mean() > 0.9
    assert model.ssd is not None and (model.ssd.hits + model.ssd.misses) > 0


def test_runtime_prefill_expert_chunks(compressed):
    """MoE prefill gives the same logits whatever the expert chunk size (only routed experts dequantised)."""
    from snug.runtime.model import LBNLModel

    rd, _ = compressed
    model = LBNLModel(rd / "model")
    ids = mx.array(np.random.default_rng(2).integers(0, 1000, size=(1, 20)).astype(np.int32))
    full = np.array(model(ids, model.new_cache()))
    model.PREFILL_EXPERT_CHUNK = 1
    one = np.array(model(ids, model.new_cache()))
    assert np.abs(full - one).max() / np.abs(full).max() < 1e-3


def test_runtime_prefill_chunks_and_stages_moe(compressed_ram):
    """MoE (fused lbnl_mm prefill): prompt chunks and per-stage evaluation give the same logits."""
    from snug.runtime.model import LBNLModel
    from test_qwen35 import _prefill_variants_match

    model = LBNLModel(compressed_ram / "model")
    _prefill_variants_match(model, mx.array(np.random.default_rng(4).integers(0, 1000, size=(1, 40)).astype(np.int32)))


def test_fused_moe_decode_matches_stepwise(compressed_ram):
    """Fused batch-1 MoE decode (5 dispatches/layer) == the step-by-step path, and == prefill."""
    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed_ram / "model")
    assert model.ssd is None and all(l["fused"] for l in model.layers)
    assert "qkv" in model.layers[0]
    ids = np.random.default_rng(3).integers(0, 1000, size=12).astype(np.int32)
    out = {}
    for fused in (True, False):
        model.FUSED_DECODE = fused
        caches = model.new_cache()
        out[fused] = np.array(mx.stack([model(mx.array([[int(t)]]), caches)[0, 0] for t in ids]))
    a, b = out[True], out[False]
    assert np.abs(a - b).max() / np.abs(b).max() < 1e-3
    assert (a.argmax(-1) == b.argmax(-1)).all()
    lp = np.array(model(mx.array(ids[None]), model.new_cache())[0])
    assert np.abs(lp - a).max() / np.abs(lp).max() < 2e-2


def test_moe_pre_topk_and_weights():
    """moe_pre's routing == argpartition/softmax on the same fp16 logits, incl. slot mapping and norm off."""
    from snug import kernels as K

    rng = np.random.default_rng(4)
    d, E, k = 256, 16, 4
    h = mx.array(rng.normal(size=(1, 1, d)).astype(np.float32))
    att = mx.array(rng.normal(size=(1, 1, d)).astype(np.float16))
    nw = mx.array((1 + 0.1 * rng.normal(size=d)).astype(np.float32))
    sig = mx.array(np.sign(rng.normal(size=d)).astype(np.float16))
    router = mx.array((0.1 * rng.normal(size=(E, d))).astype(np.float16))
    slotmap = mx.array(rng.permutation(E).astype(np.int32))
    eps = mx.array([1e-6], dtype=mx.float32)
    for norm in (True, False):
        xr, hc, w, gus, slots = K.moe_pre(h, att, nw, sig, router, slotmap, eps, 100, k, norm)
        hh = h.reshape(1, d) + att.reshape(1, d).astype(mx.float32)
        hn = mx.fast.rms_norm(hh, nw, 1e-6)
        logits = (hn.astype(mx.float16) @ router.T).astype(mx.float32)
        ref_idx = set(np.argsort(-np.array(logits[0]))[:k].tolist())
        sel = np.array(mx.array(slotmap))
        got = [int(np.where(sel == s)[0][0]) for s in np.array(slots).tolist()]
        assert set(got) == ref_idx
        assert np.array(gus).tolist() == np.array(slots).tolist() + (np.array(slots) + 100).tolist()
        p = np.array(mx.softmax(logits, axis=-1))[0]
        ref_w = p[got] / (p[got].sum() if norm else 1.0)
        assert np.allclose(np.array(w), ref_w, rtol=1e-4, atol=1e-7)
        assert np.allclose(np.array(hc), np.array(hh)[0], atol=1e-6)
        ref_xr = K.hadamard(hn, pre=sig)
        assert np.abs(np.array(xr) - np.array(ref_xr)).max() < 1e-4


@pytest.mark.parametrize("which", ["compressed_ram", "compressed_dense"])
def test_trellis_mm_prefill_matches_dequant_path(which, request):
    """lbnl_mm prefill (fp16 W tile, fp32 inputs) == the dequantise + gather_mm path (fp16), MoE and dense;
    the few-token matvec path == lbnl_mm; and prefill == token-by-token decode."""
    from snug.runtime.model import LBNLModel

    rd = request.getfixturevalue(which)
    model = LBNLModel(rd / "model")
    assert all(model._prefill_fusable(l) for l in model.layers)
    ids = mx.array(np.random.default_rng(5).integers(0, 1000, size=(1, 40)).astype(np.int32))
    out = {}
    for fused in (True, False):
        model.FUSED_PREFILL = fused
        out[fused] = np.array(model(ids, model.new_cache()))
    model.FUSED_PREFILL = True
    a, b = out[True], out[False]
    assert np.abs(a - b).max() / np.abs(b).max() < 5e-3
    assert (a.argmax(-1) == b.argmax(-1)).mean() > 0.95
    few = ids[:, :6]
    model.FEW_TOKENS = 8
    lf = np.array(model(few, model.new_cache()))
    model.FEW_TOKENS = 0
    lm = np.array(model(few, model.new_cache()))
    model.FEW_TOKENS = 8
    assert np.abs(lf - lm).max() / np.abs(lm).max() < 5e-3
    caches = model.new_cache()
    ld = np.stack([np.array(model(few[:, t : t + 1], caches)[0, 0]) for t in range(6)])
    assert np.abs(ld - lf[0]).max() / np.abs(lf[0]).max() < 2e-2


def test_trellis_mm_64_pair_tiles_match_32(compressed_ram):
    """lbnl_mm pt=64 (one weight decode per 64 pairs) == pt=32 bit for bit: expert counts 0..150 cross both tile
    sizes, gathered rows, two groups (gate+up) and the down group."""
    import snug.kernels as K
    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed_ram / "model")
    lyr = next(l for l in model.layers if l["moe"])
    E = lyr["E"]
    rng = np.random.default_rng(0)
    cnt_np = rng.choice([0, 1, 7, 31, 32, 33, 63, 64, 65, 100, 150], size=E).astype(np.int32)
    P = int(cnt_np.sum())
    off = mx.array((np.cumsum(cnt_np) - cnt_np).astype(np.int32))
    cnt = mx.array(cnt_np)
    for grp, ng, soff in ((lyr["GU"], 2, lyr["GU"]["S"]), (lyr["D"], 1, 0)):
        assert K.mm_supported(grp["m"], grp["n"])
        x = mx.array(rng.standard_normal((300, grp["n"])).astype(np.float32))
        rowidx = mx.array(rng.integers(0, 300, size=P).astype(np.int32))
        a = K.lbnl_mm(x, grp, lyr["slot"], off, cnt, P, rowidx=rowidx, ngroups=ng, soff=soff, L=model.L)
        b = K.lbnl_mm(x, grp, lyr["slot"], off, cnt, P, rowidx=rowidx, ngroups=ng, soff=soff, L=model.L, pt=64)
        assert np.array_equal(np.array(a), np.array(b))
