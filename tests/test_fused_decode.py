"""Long-row Hadamard kernels (hblk + hmix), the big-f MLP middle, and the fused hybrid decode path."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from snug import hadamard as had  # noqa: E402
from snug import kernels as K  # noqa: E402


def _had_np(x, pre=None, post=None, transpose=False):
    """Rows of x: post * H^(T) (pre * x) / sqrt(n), H = H_m0 (x) H_Q, in float64 through the Kronecker structure."""
    x = np.asarray(x, np.float64)
    R, n = x.shape
    m0, p = had.factor(n)
    Q = 1 << p
    Hm = had.small_hadamard(m0).astype(np.float64)
    HQ = had._sylvester(p).astype(np.float64)
    v = x * (np.asarray(pre, np.float64) if pre is not None else 1.0)
    X = v.reshape(R, m0, Q)
    Y = np.einsum("ac,rcq,bq->rab", Hm.T if transpose else Hm, X, HQ) / np.sqrt(n)
    Y = Y.reshape(R, n)
    return Y * (np.asarray(post, np.float64) if post is not None else 1.0)


def _signs(rng, n):
    return mx.array(np.where(rng.random(n) < 0.5, -1.0, 1.0).astype(np.float16))


@pytest.mark.parametrize("n", [10240, 12288, 17408, 2048])
@pytest.mark.parametrize("transpose", [False, True])
def test_long_hadamard_matches_kronecker(n, transpose):
    rng = np.random.default_rng(n + transpose)
    x = rng.standard_normal((3, n)).astype(np.float32)
    pre, post = _signs(rng, n), _signs(rng, n)
    got = np.array(K.hadamard(mx.array(x), pre=pre, post=post, transpose=transpose))
    ref = _had_np(x, np.array(pre), np.array(post), transpose)
    assert np.abs(got - ref).max() / np.abs(ref).max() < 2e-6
    # had_blocks + had_mix also handle rows that fit one threadgroup (n = 2048)
    got2 = np.array(K.had_mix(K.had_blocks(mx.array(x), pre), post, transpose))
    assert np.abs(got2 - ref).max() / np.abs(ref).max() < 2e-6


@pytest.mark.parametrize("f", [3840, 17408])
@pytest.mark.parametrize("k", [1, 3])
def test_moe_mid_big_f(f, k):
    """f > MID_TG_MAX: H(sig_d * SiLU(tau_g * H^T g) * (tau_u * H^T u)) through hblk -> midbig -> hmix."""
    assert f > K.MID_TG_MAX
    rng = np.random.default_rng(f + k)
    y = rng.standard_normal((2 * k, f)).astype(np.float32)
    tg, tu, sd = _signs(rng, f), _signs(rng, f), _signs(rng, f)
    got = np.array(K.moe_mid(mx.array(y), tg, tu, sd, k))
    g = _had_np(y[:k], post=np.array(tg), transpose=True)
    u = _had_np(y[k:], post=np.array(tu), transpose=True)
    a = g / (1 + np.exp(-g)) * u
    ref = _had_np(a, pre=np.array(sd))
    assert got.shape == (k, f)
    assert np.abs(got - ref).max() / np.abs(ref).max() < 1e-5


@pytest.mark.parametrize("d", [256, 5120])
@pytest.mark.parametrize("norm16", [True, False])
@pytest.mark.parametrize("has_y", [True, False])
def test_res_norm_rot_matches_ops(d, norm16, has_y):
    """Residual add of a rotated branch + RMSNorm + input rotation == the separate MLX ops of the step-by-step path."""
    rng = np.random.default_rng(d + 2 * norm16 + has_y)
    h = mx.array(rng.standard_normal(d).astype(np.float32) * 3)
    y = mx.array(rng.standard_normal((1, d)).astype(np.float32))
    tau, sig = _signs(rng, d), _signs(rng, d)
    nw = mx.array((1 + 0.3 * rng.standard_normal(d)).astype(np.float16 if norm16 else np.float32))
    eps = mx.array([1e-6], dtype=mx.float32)
    hout, xr, hn16 = K.res_norm_rot(h, y if has_y else None, tau, nw, sig, eps, norm16)
    href = h + (K.hadamard(y, post=tau, transpose=True).reshape(d) if has_y else 0)
    if norm16:
        hn = mx.fast.rms_norm(href.astype(mx.float16)[None], nw, 1e-6)
    else:
        hn = mx.fast.rms_norm(href[None], nw, 1e-6)
    xref = K.hadamard(hn, pre=sig)
    assert np.abs(np.array(hout) - np.array(href)).max() <= 1e-5 * np.abs(np.array(href)).max()
    rel = np.abs(np.array(xr) - np.array(xref)).max() / np.abs(np.array(xref)).max()
    assert rel < (2e-3 if norm16 else 2e-6)          # fp16 path: an occasional 1-ulp fp16 difference
    if norm16:
        diff = np.abs(np.array(hn16, np.float32) - np.array(hn, np.float32))
        assert (diff > 0).mean() < 0.01 and diff.max() <= 2e-3 * np.abs(np.array(hn, np.float32)).max()


from test_qwen35 import compressed35  # noqa: E402,F401  (module-scoped fixture: tiny Qwen3.5, mixer coded / 8-bit)


def test_hybrid_fused_decode_matches_stepwise(compressed35):
    """Batch-1 decode through the fused hybrid kernels == the step-by-step ops path (same logits within fp32/fp16
    rounding, same caches carried), after a prompt and over 16 tokens."""
    from snug.runtime.model import LBNLModel

    model = LBNLModel(compressed35 / "model")
    ids = np.random.default_rng(3).integers(0, 500, size=24).astype(np.int32)

    def run(fused):
        model.FUSED_DECODE = fused
        caches = model.new_cache()
        out = [model(mx.array(ids[None, :8]), caches)[0, -1]]
        for t in ids[8:]:
            out.append(model(mx.array([[int(t)]]), caches)[0, 0])
        return np.array(mx.stack(out)), caches

    lf, cf = run(True)
    ls, cs = run(False)
    if not model._hyb:          # mixer at 8-bit: the fused path doesn't apply
        assert np.array_equal(lf, ls)
        return
    assert np.abs(lf - ls).max() / np.abs(ls).max() < 1e-3
    assert (lf.argmax(-1) == ls.argmax(-1)).mean() > 0.95
    for a, b in zip(cf, cs):
        assert a.offset == b.offset == 24
        for name in ("conv", "state", "keys", "values"):
            x, y = getattr(a, name, None), getattr(b, name, None)
            if x is None:
                continue
            x, y = np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))
            assert x.shape == y.shape, name
            assert np.abs(x - y).max() <= 2e-3 * max(1e-6, np.abs(y).max()), name


@pytest.mark.parametrize("dims", [(16, 48, 128, 128), (2, 4, 32, 32)], ids=["27B", "tiny"])
def test_deltanet_pre_post_kernels_match_ops(dims):
    """dn_pre (qkv rotation, conv, SiLU, normalize_qk, beta/g) and dn_post (z rotation, gated RMSNorm, fp16 cast,
    out_proj input rotation) == the runtime's step-by-step MLX ops, at the 27B's sizes and the tiny model's."""
    from mlx_lm.models.gated_delta import compute_g, normalize_qk

    hk, hv, dk, dv = dims
    C, VD, KC = 2 * hk * dk + hv * dv, hv * dv, 4
    rng = np.random.default_rng(hk)
    yq = mx.array(rng.standard_normal((1, C)).astype(np.float32))
    tau = _signs(rng, C)
    tail = mx.array(rng.standard_normal((1, KC - 1, C)).astype(np.float32))
    cw = mx.array((0.5 * rng.standard_normal((C, KC))).astype(np.float32))
    ba = mx.array(rng.standard_normal((1, 2 * hv)).astype(np.float16))
    alog = mx.array(rng.uniform(-2, 1, hv).astype(np.float32))
    dtb = mx.array(rng.standard_normal(hv).astype(np.float32))
    qs = mx.array(np.array([dk ** -1.0, dk ** -0.5, 1e-6 * dk ** -1.0], dtype=np.float32))
    q, k, v, tail2, g, beta = K.dn_pre(K.had_blocks(yq), tau, tail, cw, ba, alog, dtb, qs, hk, hv, dk, dv)
    # reference (model.deltanet's ops for T = 1)
    qkv = K.hadamard(yq, post=tau, transpose=True)[None]
    xin = mx.concatenate([tail, qkv], axis=1)
    conv = xin[:, 0:1] * cw[:, 0]
    for j in range(1, KC):
        conv = conv + xin[:, j:j + 1] * cw[:, j]
    conv = conv * mx.sigmoid(conv)
    qr, kr = normalize_qk(conv[..., :hk * dk].reshape(1, 1, hk, dk), conv[..., hk * dk:2 * hk * dk].reshape(1, 1, hk, dk),
                          inv_scale=dk ** -0.5, eps=1e-6)
    baf = ba.astype(mx.float32)
    close = lambda a, b, tol: np.abs(np.array(a).ravel() - np.array(b).ravel()).max() <= tol * np.abs(np.array(b)).max()
    assert close(q, qr, 1e-5) and close(k, kr, 1e-5)
    assert close(v, conv[..., 2 * hk * dk:], 1e-5)
    assert close(tail2, xin[:, 1:], 1e-6)
    assert close(beta, mx.sigmoid(baf[0, :hv]), 1e-6)
    assert close(g, compute_g(alog, baf[0, hv:], dtb), 1e-5)
    # dn_post
    o = mx.array(rng.standard_normal(VD).astype(np.float32))
    yz = mx.array(rng.standard_normal((1, VD)).astype(np.float32))
    tz, sig2 = _signs(rng, VD), _signs(rng, VD)
    gn = mx.array((1 + 0.2 * rng.standard_normal(dv)).astype(np.float32))
    eps = mx.array([1e-6], dtype=mx.float32)
    got = K.dn_post(o, yz, tz, gn, sig2, eps, dv)
    z = K.hadamard(yz, post=tz, transpose=True)
    on = mx.fast.rms_norm(o.reshape(1, 1, hv, dv), gn, 1e-6) * (z * mx.sigmoid(z)).reshape(1, 1, hv, dv)
    ref = K.hadamard(on.reshape(1, VD).astype(mx.float16), pre=sig2)
    assert close(got, ref, 2e-3)       # fp16 cast in between: an occasional 1-ulp difference
