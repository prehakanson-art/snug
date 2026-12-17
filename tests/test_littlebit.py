import numpy as np
import pytest
import torch

from snug import littlebit as lb


def test_rank_and_bits_math():
    m, n = 768, 2048
    r = lb.base_rank(m, n, 0.3)
    assert r % 32 == 0 and r > 0
    assert lb.base_bits(m, n, r) <= 0.3
    assert lb.base_bits(m, n, r + 32) > lb.base_bits(m, n, r)
    # formula: r(m+n) sign bits + 16(m+n+r) scale bits
    assert abs(lb.base_bits(m, n, 128) - (128 * (m + n) + 16 * (m + n + 128)) / (m * n)) < 1e-12
    assert lb.base_rank(m, n, 0) == 0


def test_pack_unpack_signs():
    rng = np.random.default_rng(0)
    for cols in (32, 64, 100, 2048):
        S = rng.standard_normal((3, 17, cols))
        P = lb.pack_signs(S)
        assert P.dtype == np.uint32 and P.shape == (3, 17, (cols + 31) // 32)
        U = lb.unpack_signs(P, cols)
        assert np.array_equal(U, np.where(S < 0, -1.0, 1.0).astype(np.float32))
    # LittleBit convention: -1 -> bit 1, LSB first
    P = lb.pack_signs(np.array([[-1.0, 1.0, -1.0] + [1.0] * 29]))
    assert int(P[0, 0]) == 0b101


def low_rank_plus_noise(E, m, n, r, noise, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(E, m, r, generator=g)
    B = torch.randn(E, r, n, generator=g)
    return A @ B / np.sqrt(r) + noise * torch.randn(E, m, n, generator=g)


def test_base_init_reduces_error_with_rank():
    W = low_rank_plus_noise(2, 256, 512, 64, 0.3)
    errs = []
    for r in (32, 64, 128):
        p = lb.init_base(W, r, itq_iters=10)
        Wb = lb.base_weight(p)
        errs.append(float(((W - Wb) ** 2).sum() / (W ** 2).sum()))
    assert errs[0] > errs[1] > errs[2]
    assert errs[1] < 0.6
    assert p["U"].shape == (2, 256, 128) and p["V"].shape == (2, 128, 512)
    assert p["u1"].shape == (2, 256) and p["mid"].shape == (2, 128) and p["v2"].shape == (2, 512)


def test_itq_and_refine_help():
    W = low_rank_plus_noise(1, 256, 512, 32, 0.1, seed=3)

    def err(itq, ref):
        p = lb.init_base(W, 64, itq_iters=itq, refine_iters=ref)
        return float(((W - lb.base_weight(p)) ** 2).sum() / (W ** 2).sum())

    e_plain = err(0, 0)
    e_itq = err(20, 0)
    e_full = err(20, 3)
    assert e_itq < e_plain
    assert e_full <= e_itq + 1e-6
