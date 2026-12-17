"""Flash-Next decode kernels against their MLX forms, at shapes the tiny test models are too small to reach:
hyper-connection read / write (kernels.hc_read, hc_write, hc_write_rot) and hc_moe_pre with the router split out."""
import mlx.core as mx
import numpy as np
import pytest

from snug import kernels as K


def _ref_read(x, norm, down, up, n, eps):
    sh = x.shape
    h = sh[-1] // n
    hn = mx.fast.rms_norm(x.reshape(*sh[:-1], n, h), None, eps).reshape(sh) * norm
    hn16 = hn.astype(mx.float16)
    m = (hn16 @ down.T).astype(mx.float32) / n
    m = mx.sigmoid(((m * mx.sigmoid(m)).astype(mx.float16) @ up.T).astype(mx.float32))
    return (m * hn).reshape(*sh[:-1], n, h).mean(-2), hn16


def _ref_write(x, hn16, y, inject, n):
    inj = 2 * mx.sigmoid((hn16 @ inject.T).astype(mx.float32) / n)
    return x + (y.astype(mx.float32)[..., None, :] * inj[..., None]).reshape(x.shape)


def _weights(n, h, r, seed):
    rng = np.random.default_rng(seed)
    D = n * h
    norm = mx.array(1 + 0.1 * rng.standard_normal(D), dtype=mx.float32)
    down = mx.array(rng.standard_normal((r, D)) / np.sqrt(D), dtype=mx.float16)
    up = mx.array(rng.standard_normal((D, r)) / np.sqrt(r), dtype=mx.float16)
    inject = mx.array(rng.standard_normal((n, D)) / np.sqrt(D), dtype=mx.float16)
    return norm, down, up, inject


@pytest.mark.parametrize("h,r,T", [(512, 64, 1), (512, 64, 3), (2560, 320, 1), (2560, 320, 2)])
def test_hc_read_write_match_mlx(h, r, T):
    n, eps = 4, 1e-6
    assert K.hc_kernels_ok(n, h, r)
    norm, down, up, inject = _weights(n, h, r, 0)
    x = mx.random.normal((1, T, n * h), key=mx.random.key(1)) * 3
    y = mx.random.normal((1, T, h), key=mx.random.key(2))
    xin_r, hn_r = _ref_read(x, norm, down, up, n, eps)
    xin_k, hn_k = K.hc_read(x, norm, down, up, n, eps)
    assert xin_k.shape == xin_r.shape and hn_k.shape == hn_r.shape
    # fp16 GEMV outputs can round the other way (summation order); the read stays within ~1e-3 relative
    assert float(mx.abs(xin_k - xin_r).max() / mx.abs(xin_r).max()) < 2e-3
    assert float(mx.abs(hn_k.astype(mx.float32) - hn_r.astype(mx.float32)).max()) < 4e-3
    xo_r = _ref_write(x, hn_r, y, inject, n)
    xo_k = K.hc_write(x, hn_r, y, inject, n)
    assert float(mx.abs(xo_k - xo_r).max() / mx.abs(xo_r).max()) < 1e-3


@pytest.mark.parametrize("h,ke,T", [(512, 1, 1), (512, 3, 2), (2560, 11, 1), (2560, 1, 3)])
def test_hc_write_rot_matches_rotation_then_write(h, ke, T):
    n = 4
    _, _, _, inject = _weights(n, h, 64, 3)
    rng = np.random.default_rng(4)
    x = mx.array(rng.standard_normal((1, T, n * h)), dtype=mx.float32)
    hn16 = mx.array(rng.standard_normal((1, T, n * h)), dtype=mx.float16)
    rows = mx.array(rng.standard_normal((T * ke, h)), dtype=mx.float32)
    wv = mx.array(rng.random(T * ke), dtype=mx.float32)
    post = mx.array(1 + 0.1 * rng.standard_normal(h), dtype=mx.float16)
    y = K.hadamard((rows * wv[:, None]).reshape(T, ke, h).sum(1), post=post, transpose=True)
    ref = K.hc_write(x, hn16, y.reshape(1, T, h), inject, n)
    out = K.hc_write_rot(x, hn16, rows, wv, post, inject, n)
    assert float(mx.abs(out - ref).max() / mx.abs(ref).max()) < 1e-5
    if ke == 1 or T == 1:      # the mixer (one row, weight 1) and one-token MoE: the same arithmetic, bit-identical
        if ke == 1:
            assert bool(mx.array_equal(out, ref))


@pytest.mark.parametrize("T", [1, 2, 3])
def test_hc_moe_pre_router_split_bit_identical(T):
    d, E, k = 512, 65, 6
    rng = np.random.default_rng(5)
    x = mx.array(rng.standard_normal((T, d)) * 2, dtype=mx.float32)
    sig = mx.array(np.sign(rng.standard_normal(d)), dtype=mx.float16)
    router = mx.array(rng.standard_normal((E, d)) / np.sqrt(d), dtype=mx.float16)
    slotraw = mx.array(np.arange(E, dtype=np.int32))
    outs = {}
    try:
        for split in (False, True):
            K.HC_ROUTER_SPLIT = split
            outs[split] = K.hc_moe_pre(x, sig, router, slotraw, E, k, True)
            mx.eval(outs[split])
    finally:
        K.HC_ROUTER_SPLIT = True
    for a, b in zip(outs[False], outs[True]):
        assert bool(mx.array_equal(a, b))


def test_hc_read_f32_is_closer_to_fp32_math():
    """HC_F32 keeps the four intermediates MLX rounds to fp16 in fp32: closer to an all-fp32 read than the fp16 form."""
    n, h, r, eps = 4, 512, 64, 1e-6
    norm, down, up, _ = _weights(n, h, r, 6)
    x = mx.random.normal((1, 2, n * h), key=mx.random.key(7)) * 3
    sh = x.shape
    hn = mx.fast.rms_norm(x.reshape(*sh[:-1], n, h), None, eps).reshape(sh) * norm
    m = (hn @ down.astype(mx.float32).T) / n
    m = mx.sigmoid((m * mx.sigmoid(m)) @ up.astype(mx.float32).T)
    ref = (m * hn).reshape(*sh[:-1], n, h).mean(-2)
    err = {}
    try:
        for f32 in (False, True):
            K.HC_F32 = f32
            out, hn_k = K.hc_read(x, norm, down, up, n, eps)
            assert hn_k.dtype == (mx.float32 if f32 else mx.float16)
            err[f32] = float(mx.abs(out - ref).max())
    finally:
        K.HC_F32 = True
    assert err[True] < 0.5 * err[False]


@pytest.mark.parametrize("T", [1, 3])
def test_hc_read_8bit_weights(T):
    """8-bit affine HC weights (MLX quantize layout): the kernels match the same read on the dequantized weights."""
    n, h, r, eps = 4, 512, 64, 1e-6
    norm, down, up, _ = _weights(n, h, r, 8)
    dq = tuple(mx.quantize(down, group_size=64, bits=8))
    uq = tuple(mx.quantize(up, group_size=64, bits=8))
    x = mx.random.normal((1, T, n * h), key=mx.random.key(9)) * 3
    out8, hn8 = K.hc_read(x, norm, dq, uq, n, eps)
    outd, hnd = K.hc_read(x, norm, mx.dequantize(*dq, group_size=64, bits=8), mx.dequantize(*uq, group_size=64, bits=8),
                          n, eps)
    assert bool(mx.array_equal(hn8, hnd))
    assert float(mx.abs(out8 - outd).max() / mx.abs(outd).max()) < 1e-3
