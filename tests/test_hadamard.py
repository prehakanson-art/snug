import mlx.core as mx
import numpy as np
import pytest
import torch

from snug import hadamard as had
from snug import kernels as K

DIMS = [128, 768, 1024, 2048, 3072, 5120]


@pytest.mark.parametrize("n", DIMS)
def test_orthonormal_and_roundtrip(n):
    H = had.hadamard_matrix(n)
    assert np.abs(H @ H.T - np.eye(n)).max() < 1e-10
    rng = np.random.default_rng(n)
    x = rng.standard_normal((3, n))
    s = had.random_signs(n, 7)
    y = had.fwd_np(x, s)
    assert np.allclose(had.inv_np(y, s), x, atol=1e-10)


def test_weight_rotation_roundtrip_and_equivariance():
    rng = np.random.default_rng(0)
    m, n = 768, 2048
    W = rng.standard_normal((m, n))
    tau, sig = had.random_signs(m, 1), had.random_signs(n, 2)
    Wr = had.rotate_weight_np(W, tau, sig)
    assert np.allclose(had.unrotate_weight_np(Wr, tau, sig), W, atol=1e-9)
    x = rng.standard_normal((4, n))
    # y = W x  ==  inv( W' fwd(x) )
    y = x @ W.T
    y2 = had.inv_np(had.fwd_np(x, sig) @ Wr.T, tau)
    assert np.allclose(y, y2, atol=1e-8)
    # incoherence: max/rms shrinks for a spiky matrix
    Ws = np.zeros((m, n)); Ws[3, 5] = 100.0; Ws += 0.01 * rng.standard_normal((m, n))
    r = had.rotate_weight_np(Ws, tau, sig)
    assert np.abs(r).max() / np.sqrt((r ** 2).mean()) < np.abs(Ws).max() / np.sqrt((Ws ** 2).mean()) / 10


def test_torch_matches_numpy():
    n = 768
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, n)).astype(np.float32)
    s = had.random_signs(n, 3)
    y = had.fwd_t(torch.tensor(x), torch.tensor(s)).numpy()
    assert np.allclose(y, had.fwd_np(x, s), atol=1e-4)
    z = had.inv_t(torch.tensor(y), torch.tensor(s)).numpy()
    assert np.allclose(z, x, atol=1e-4)


@pytest.mark.parametrize("n", DIMS)
def test_metal_kernel(n):
    rng = np.random.default_rng(n + 1)
    x = rng.standard_normal((6, n)).astype(np.float32)
    pre, post = had.random_signs(n, 1), had.random_signs(n, 2)
    o = np.array(K.hadamard(mx.array(x), mx.array(pre.astype(np.float16)), mx.array(post.astype(np.float16))))
    assert np.abs(o - had.fwd_np(x, pre) * post).max() < 1e-4
    # inverse transform recovers the input
    back = np.array(K.hadamard(mx.array(o), mx.array(post.astype(np.float16)), mx.array(pre.astype(np.float16)),
                               transpose=True))
    assert np.abs(back - x).max() < 1e-4


@pytest.mark.parametrize("n", [10240, 17408])
def test_metal_hadamard_beyond_threadgroup_size(n):
    """Rows longer than one threadgroup buffer (Qwen3.8-27B: 17408 = 68 x 256) use the Kronecker two-step path."""
    import mlx.core as mx

    from snug import kernels as K

    assert n > K.HAD_TG_MAX
    rng = np.random.default_rng(n)
    H = had.hadamard_matrix(n)
    x = rng.standard_normal((2, n))
    pre, post = np.sign(rng.standard_normal(n)), np.sign(rng.standard_normal(n))
    for tr in (False, True):
        ref = post * ((pre * x) @ (H if tr else H.T))
        out = np.array(K.hadamard(mx.array(x.astype(np.float32)), pre=mx.array(pre.astype(np.float16)),
                                  post=mx.array(post.astype(np.float16)), transpose=tr))
        assert np.abs(out - ref).max() / np.abs(ref).max() < 1e-5
    # moe_mid's stand-alone fallback (f too long for its fused kernel) == the formula
    k = 2
    y = rng.standard_normal((2 * k, n))
    tg, tu, sd = (np.sign(rng.standard_normal(n)) for _ in range(3))
    g, u = tg * (y[:k] @ H), tu * (y[k:] @ H)
    ref = ((sd * (g / (1 + np.exp(-g)) * u)) @ H.T)
    out = np.array(K.moe_mid(mx.array(y.astype(np.float32)), *(mx.array(t.astype(np.float16)) for t in (tg, tu, sd)), k))
    assert np.abs(out - ref).max() / np.abs(ref).max() < 1e-5
