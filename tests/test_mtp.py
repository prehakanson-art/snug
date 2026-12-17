"""MTP head packing/loading, cache rewind, and self-speculative decoding on the tiny Qwen3.5."""
import json
import shutil

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from test_qwen35 import compressed35  # noqa: E402,F401  (module-scoped fixture: tiny Qwen3.5, mixer coded / 8-bit)


def _random_mtp_source(src_model, dst, seed=0):
    """A checkpoint dir holding only random mtp.* tensors for the tiny model (its config.json)."""
    import torch
    from safetensors.torch import save_file

    cfg = json.loads((src_model / "config.json").read_text())
    c = cfg.get("text_config", cfg)
    d, f, H, KV, hd = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"], c["num_key_value_heads"], \
        c["head_dim"]
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.05: (torch.randn(*s, generator=g) * sc).to(torch.bfloat16)
    T = {"mtp.fc.weight": r(d, 2 * d), "mtp.layers.0.self_attn.q_proj.weight": r(2 * H * hd, d),
         "mtp.layers.0.self_attn.k_proj.weight": r(KV * hd, d), "mtp.layers.0.self_attn.v_proj.weight": r(KV * hd, d),
         "mtp.layers.0.self_attn.o_proj.weight": r(d, H * hd), "mtp.layers.0.mlp.gate_proj.weight": r(f, d),
         "mtp.layers.0.mlp.up_proj.weight": r(f, d), "mtp.layers.0.mlp.down_proj.weight": r(d, f)}
    for n, size in (("pre_fc_norm_embedding", d), ("pre_fc_norm_hidden", d), ("norm", d),
                    ("layers.0.input_layernorm", d), ("layers.0.post_attention_layernorm", d),
                    ("layers.0.self_attn.q_norm", hd), ("layers.0.self_attn.k_norm", hd)):
        T[f"mtp.{n}.weight"] = r(size, sc=0.2)        # zero-centred: the model uses 1 + w
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text(json.dumps(cfg))
    save_file(T, str(dst / "model.safetensors"))
    return dst, T


@pytest.fixture()
def mtp_model(compressed35, tmp_path):
    from snug.runtime import mtp
    from snug.runtime.model import LBNLModel

    md = tmp_path / "model"
    shutil.copytree(compressed35 / "model", md)
    src = json.loads((md / "littlebit_nl.json").read_text())["source_model"]
    from pathlib import Path

    msrc, T = _random_mtp_source(Path(src), tmp_path / "mtp_src")
    p = mtp.pack(msrc, md, bits=8)
    W = mx.load(str(p))
    # norms carry the zero-centred 1; linears are 8-bit affine of the bf16 weights
    assert np.allclose(np.array(W["norm.weight"], np.float32), T["mtp.norm.weight"].float().numpy() + 1, atol=1e-3)
    deq = mx.dequantize(W["fc.weight"], W["fc.scales"], W["fc.biases"], group_size=64, bits=8)
    assert np.abs(np.array(deq, np.float32) - T["mtp.fc.weight"].float().numpy()).max() < 2e-3
    model = LBNLModel(md, mtp=True)
    assert model.mtp is not None and LBNLModel(md).mtp is None
    return model


def _plain(model, prompt, n):
    from snug.runtime.generate import generate

    return [t for t, _ in generate(model, prompt, n, 0.0)]


def _self_consistent(model, prompt, out, tol=2e-3):
    """Every generated token is the argmax (within tol) of one full pass over prompt + output."""
    lg = np.array(model(mx.array([prompt + out], dtype=mx.int32), model.new_cache())[0], np.float64)
    P = len(prompt)
    for i, t in enumerate(out):
        row = lg[P - 1 + i]
        assert row[t] >= row.max() - tol * max(1.0, np.abs(row).max()), (i, t, int(row.argmax()))


def test_rewind_matches_shorter_pass(mtp_model):
    """A tracked 3-token pass rewound to keep tokens == a keep-token pass from the same caches."""
    from snug.runtime.model import DeltaCache

    model = mtp_model
    model.MULTI_TOKEN_MV = False      # exact path comparison (the fp16-input kernel is tested separately)
    rng = np.random.default_rng(5)
    prompt = rng.integers(0, 500, size=12).astype(np.int32)
    nxt = rng.integers(0, 500, size=3).astype(np.int32)
    for keep in (1, 2):
        ca, cb = model.new_cache(), model.new_cache()
        for c in (ca, cb):
            model.hidden(mx.array(prompt[None]), c)
            for x in c:
                if isinstance(x, DeltaCache):
                    x.track = True
        model.hidden(mx.array(nxt[None]), ca)
        model.rewind(ca, keep)
        fused = model.FUSED_DECODE
        model.FUSED_DECODE = False      # keep=1: the step-by-step 1-token path (same mixer ops as the T > 1 pass)
        try:
            model.hidden(mx.array(nxt[None, :keep]), cb)
        finally:
            model.FUSED_DECODE = fused
        tol = 1e-5 if keep > 1 else 1e-4      # 1-token MLP kernels round differently
        for x, y in zip(ca, cb):
            assert x.offset == y.offset == len(prompt) + keep
            for name in ("conv", "state"):
                if getattr(x, name, None) is not None:
                    u, v = np.array(getattr(x, name)), np.array(getattr(y, name))
                    assert np.abs(u - v).max() <= tol * max(1e-6, np.abs(v).max()), name
        # the next pass sees the same context
        t = mx.array([[int(nxt[keep % 3])] * 2], dtype=mx.int32)
        la, lb = model(t, ca), model(t, cb)
        assert np.abs(np.array(la) - np.array(lb)).max() < 1e-4 * np.abs(np.array(lb)).max()


@pytest.mark.parametrize("k", [1, 2, 3])
def test_spec_greedy_matches_plain(mtp_model, k):
    """With the (random) MTP head as drafter, speculative greedy output == plain greedy output."""
    from snug.runtime.generate import generate_spec

    model = mtp_model
    prompt = [int(t) for t in np.random.default_rng(7).integers(0, 500, size=10)]
    ref = _plain(model, prompt, 20)
    st = {}
    out = [t for t, _ in generate_spec(model, prompt, 20, 0.0, k=k, stats=st)]
    assert len(out) == 20 and st["rounds"] > 0
    if out != ref:
        _self_consistent(model, prompt, out)
    else:
        assert out == ref


class _Oracle:
    """Drafts the reference continuation, wrong at every third position: exercises partial acceptance."""

    def __init__(self, ref, P):
        self.ref, self.P, self.seq = ref, P, 0

    def feed(self, tokens, hidden):
        self.seq += len(tokens)

    def propose(self, k):
        j = self.seq - (self.P - 1)          # tokens generated so far
        d = [(self.ref[j + i] + ((j + i) % 3 == 2)) % 500 if j + i < len(self.ref) else 0 for i in range(k)]
        return mx.array(np.array(d, np.int32))


@pytest.mark.parametrize("k", [2, 3])
def test_spec_partial_acceptance(mtp_model, k):
    from snug.runtime.generate import generate_spec

    model = mtp_model
    prompt = [int(t) for t in np.random.default_rng(9).integers(0, 500, size=10)]
    ref = _plain(model, prompt, 24)
    st = {}
    out = [t for t, _ in generate_spec(model, prompt, 24, 0.0, k=k, drafter=_Oracle(ref, len(prompt)), stats=st)]
    assert st["accepted"] > st["rounds"] // 2          # most rounds keep at least one draft
    assert st["accepted"] < st["drafted"]              # and some drafts are rejected
    if out != ref:
        _self_consistent(model, prompt, out)


def test_spec_sampling_runs(mtp_model):
    from snug.runtime.generate import generate_spec

    mx.random.seed(0)
    prompt = [int(t) for t in np.random.default_rng(11).integers(0, 500, size=10)]
    out = [t for t, _ in generate_spec(mtp_model, prompt, 16, 0.8, k=2)]
    assert len(out) == 16 and all(0 <= t < 512 for t in out)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_multi_token_matvec_matches_single(k):
    """lbnl_matvec_tokens (each weight decoded once for 2-3 inputs) == the 1-token kernel on the fp16-rounded inputs."""
    from snug import kernels as K

    rng = np.random.default_rng(k)
    m, n = 68, 2048                     # m: a partial last threadgroup; n: several chunks per lane
    codes = rng.integers(0, 2**32, size=(2 * m * (n // 32) * k), dtype=np.uint64).astype(np.uint32)
    g = dict(m=m, n=n, r=0, codes=mx.array(codes), code_off=mx.array(np.array([0, m * (n // 32) * k], np.uint32)),
             kbits=mx.array(np.array([k, k], np.uint32)),
             scale=mx.array((0.5 + rng.random((2, m))).astype(np.float16)))
    for T in (2, 3):
        assert K.mvt_supported(g, T)
        x = mx.array(rng.standard_normal((T, n)).astype(np.float32))
        y = K.lbnl_matvec_tokens(x, g, mx.array([1, 0], dtype=mx.int32))
        xh = x.astype(mx.float16).astype(mx.float32)
        for i, slot in enumerate((1, 0)):
            ref = K.lbnl_matvec(xh, g, mx.full((T,), slot, mx.int32), T)
            assert np.array_equal(np.array(y[i]), np.array(ref)), (T, slot)
    assert not K.mvt_supported(g, 1) and not K.mvt_supported(g, K.MVT_MAX_TOKENS + 1)


def test_multi_token_pass_close_to_gathered(mtp_model):
    """A 3-token pass with the multi-token kernels ~= the gathered path (fp16 input rounding only)."""
    model = mtp_model
    ids = mx.array(np.random.default_rng(3).integers(0, 500, size=(1, 11)).astype(np.int32))
    outs = []
    for flag in (True, False):
        model.MULTI_TOKEN_MV = flag
        c = model.new_cache()
        model.hidden(ids[:, :8], c)
        outs.append(np.array(model(ids[:, 8:], c)))
    model.MULTI_TOKEN_MV = True
    a, b = outs
    assert np.abs(a - b).max() <= 5e-3 * np.abs(b).max()
    assert (a.argmax(-1) == b.argmax(-1)).all()
