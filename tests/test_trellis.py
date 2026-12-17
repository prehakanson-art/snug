import mlx.core as mx
import numpy as np
import pytest
import torch

from snug import kernels as K
from snug import littlebit as lb
from snug import trellis as tr


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_pack_unpack_symbols(k):
    rng = np.random.default_rng(k)
    V = tr.vdim(k)
    sym = rng.integers(0, 1 << (k * V), size=(5, 7, tr.CHUNK // V))
    w = tr.pack_symbols(sym, k)
    assert w.shape == (5, 7, k)
    assert np.array_equal(tr.unpack_symbols(w, k), sym)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_reference_encode_decode_consistent(k):
    rng = np.random.default_rng(10 + k)
    x = (rng.standard_normal((16, tr.TILE_T)) * tr.CODE_STD).astype(np.float32)
    words, vals, err = tr.quantize_tiles(x, k, backend="ref")
    codes = tr.tiles_to_rows(words, 16 * tr.TILE_ROWS // 4 * 1 if False else 4 * 4, 4, k) if False else None
    # tiles are (row block, chunk): treat as m=4*16 rows x 1 chunk
    codes = words.reshape(16, tr.TILE_ROWS, k)[:, :, None, :].reshape(16 * tr.TILE_ROWS, 1, k)
    dec = tr.decode_ref(codes, k)  # [64, 32]
    assert np.array_equal(dec.reshape(16, tr.TILE_T), vals)
    assert np.allclose(err, ((x - vals) ** 2).sum(1), rtol=1e-4)
    mse = ((x - vals) ** 2).mean() / tr.CODE_STD ** 2
    assert mse < 1.6 * tr.GAUSS_MSE[k]


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_metal_viterbi_matches_reference(k):
    rng = np.random.default_rng(20 + k)
    x = (rng.standard_normal((32, tr.TILE_T)) * tr.CODE_STD).astype(np.float32)
    wm, vm, em = K.viterbi_tiles(x, k)
    wr, vr, er = tr.quantize_tiles(x, k, backend="ref")
    assert np.array_equal(wm, wr)
    assert np.array_equal(vm, vr)
    assert np.allclose(em, er, rtol=1e-4)


def _random_group(rng, m, n, r, ks):
    flat, offs, scales, dense = [], [], [], []
    off = 0
    for k in ks:
        x = (rng.standard_normal((m // 4 * n // 32, 128)) * tr.CODE_STD).astype(np.float32)
        w, v, _ = K.viterbi_tiles(x, k)
        codes = tr.tiles_to_rows(w, m, n // 32, k)
        raw = tr.decode_ref(codes, k)
        assert np.array_equal(raw, tr.tiles_to_weights(v, m, n))
        sc = (0.01 + 0.1 * rng.random(m)).astype(np.float16)
        flat.append(codes.reshape(-1)); offs.append(off); off += codes.size; scales.append(sc)
        dense.append(raw * sc.astype(np.float32)[:, None])
    S = len(ks)
    grp = dict(m=m, n=n, r=r, codes=mx.array(np.concatenate(flat)), code_off=mx.array(np.array(offs, np.uint32)),
               kbits=mx.array(np.array(ks, np.uint32)), scale=mx.array(np.stack(scales)))
    ref = [d.copy() for d in dense]
    if r > 0:
        U = rng.standard_normal((S, m, r)); V = rng.standard_normal((S, r, n))
        u1 = (rng.random((S, m)) + 0.5).astype(np.float16)
        mid = (rng.random((S, r)) * 0.01).astype(np.float16)
        v2 = (rng.random((S, n)) + 0.5).astype(np.float16)
        grp.update(sU=mx.array(lb.pack_signs(U)), sV=mx.array(lb.pack_signs(V)), u1=mx.array(u1), mid=mx.array(mid),
                   v2=mx.array(v2))
        for s in range(S):
            Su, Sv = np.where(U[s] < 0, -1.0, 1.0), np.where(V[s] < 0, -1.0, 1.0)
            ref[s] = ref[s] + (u1[s].astype(np.float32)[:, None] * Su * mid[s].astype(np.float32)[None]) @ (
                Sv * v2[s].astype(np.float32)[None])
    return grp, dense, ref


@pytest.mark.parametrize("r", [0, 64])
def test_trellis_matvec_kernel_vs_reference(r):
    rng = np.random.default_rng(5)
    m, n = 128, 768
    grp, dense, ref = _random_group(rng, m, n, r, [2, 3, 4, 5])
    slots = np.array([2, 0, 3, 1], np.int32)
    x = rng.standard_normal((4, n)).astype(np.float32)
    y = np.array(K.lbnl_matvec(mx.array(x), grp, mx.array(slots), xrows=4))
    for i, s in enumerate(slots):
        yr = ref[s] @ x[i]
        assert np.abs(y[i] - yr).max() <= 1e-4 * np.abs(yr).max() + 1e-6
    # shared input (gate/up style)
    y1 = np.array(K.lbnl_matvec(mx.array(x[:1]), grp, mx.array(slots), xrows=1))
    for i, s in enumerate(slots):
        yr = ref[s] @ x[0]
        assert np.abs(y1[i] - yr).max() <= 1e-4 * np.abs(yr).max() + 1e-6


def test_dequant_kernel():
    rng = np.random.default_rng(6)
    grp, dense, _ = _random_group(rng, 64, 256, 0, [3, 2, 5, 4])
    out = np.array(K.lbnl_dequant(grp, mx.array(np.array([1, 0, 2, 3], np.int32)))).astype(np.float32)
    for i, s in enumerate([1, 0, 2, 3]):
        assert np.abs(out[i] - dense[s]).max() < 2e-3 * np.abs(dense[s]).max()


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_fast_viterbi_identical_to_v1(k):
    """The optimised encoder (v2) makes exactly the same decisions as the original kernel (v1)."""
    from snug import kernels as K

    x = (np.random.default_rng(k).standard_normal((96, tr.TILE_T)) * tr.code_std(16)).astype(np.float32)
    a = K.viterbi_tiles(x, k, version=1)
    b = K.viterbi_tiles(x, k, version=2)
    for u, v in zip(a, b):
        assert np.array_equal(u, v)
