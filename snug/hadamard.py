"""Randomized Hadamard transforms (RHT) used for incoherence processing.

A linear layer ``y = W x`` (W is m x n) is stored in a rotated basis::

    W' = V_m W V_n^T,      V_n = Hn diag(sigma_n)    (Hn orthonormal Hadamard)

so that at runtime::

    x~ = V_n x = Hn (sigma * x)             ("forward" transform, input side)
    y~ = W' x~
    y  = V_m^T y~ = tau * (Hm^T y~)        ("inverse" transform, output side)

Hadamard sizes n = m0 * 2^p are supported with H_n = H_m0 (x) H_{2^p} (Kronecker), where H_m0 is a
Paley Hadamard matrix (m0 in 1, 2, 4, 12, 20, 28, ...). The same construction is used by the
torch pipeline (dense matmul) and by the Metal runtime kernel (FWHT + small dense m0 step).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _is_prime(q: int) -> bool:
    if q < 2:
        return False
    i = 2
    while i * i <= q:
        if q % i == 0:
            return False
        i += 1
    return True


def _jacobsthal(q: int) -> np.ndarray:
    sq = np.zeros(q, dtype=np.int64)
    for x in range(1, q):
        sq[(x * x) % q] = 1
    chi = np.array([0] + [1 if sq[a] else -1 for a in range(1, q)], dtype=np.int64)
    idx = (np.arange(q)[None, :] - np.arange(q)[:, None]) % q
    return chi[idx]


def _paley1(q: int) -> np.ndarray:
    """Paley construction I, q prime, q = 3 mod 4 -> order q + 1."""
    Q = _jacobsthal(q)
    n = q + 1
    S = np.zeros((n, n), dtype=np.int64)
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Q
    return S + np.eye(n, dtype=np.int64)


def _paley2(q: int) -> np.ndarray:
    """Paley construction II, q prime, q = 1 mod 4 -> order 2(q + 1)."""
    Q = _jacobsthal(q)
    n = q + 1
    C = np.zeros((n, n), dtype=np.int64)
    C[0, 1:] = 1
    C[1:, 0] = 1
    C[1:, 1:] = Q
    A = np.array([[1, 1], [1, -1]], dtype=np.int64)
    B = np.array([[1, -1], [-1, -1]], dtype=np.int64)
    return np.kron(C, A) + np.kron(np.eye(n, dtype=np.int64), B)


@lru_cache(maxsize=None)
def small_hadamard(m0: int) -> np.ndarray:
    """Return an (unnormalized, +-1) Hadamard matrix of order m0, or raise."""
    if m0 == 1:
        return np.ones((1, 1), dtype=np.int64)
    if m0 == 2:
        return np.array([[1, 1], [1, -1]], dtype=np.int64)
    if m0 % 4 != 0:
        raise ValueError(f"no Hadamard matrix of order {m0}")
    q = m0 - 1
    if _is_prime(q) and q % 4 == 3:
        H = _paley1(q)
    elif m0 % 2 == 0 and _is_prime(m0 // 2 - 1) and (m0 // 2 - 1) % 4 == 1:
        H = _paley2(m0 // 2 - 1)
    else:
        raise ValueError(f"no Paley Hadamard construction for order {m0}")
    assert np.array_equal(H @ H.T, m0 * np.eye(m0, dtype=np.int64)), m0
    return H


MAX_M0 = 512   # larger Paley orders cost O(m0) per element in the kernels (and O(m0^2) memory to build)


@lru_cache(maxsize=None)
def factor(n: int) -> tuple[int, int]:
    """Factor n = m0 * 2^p with an available small Hadamard order m0 <= MAX_M0 (smallest m0 wins)."""
    p = 0
    while n % (2 ** (p + 1)) == 0:
        p += 1
    for pp in range(p, -1, -1):
        m0 = n // (2 ** pp)
        if m0 > MAX_M0:
            break
        try:
            small_hadamard(m0)
            return m0, pp
        except ValueError:
            continue
    raise ValueError(f"dimension {n} has no supported Hadamard factorization")


def supported(n: int) -> bool:
    try:
        factor(n)
        return True
    except ValueError:
        return False


def _sylvester(p: int) -> np.ndarray:
    H = np.ones((1, 1), dtype=np.float64)
    for _ in range(p):
        H = np.block([[H, H], [H, -H]])
    return H


@lru_cache(maxsize=16)
def hadamard_matrix(n: int) -> np.ndarray:
    """Orthonormal Hadamard matrix of order n (float64), H = (H_m0 kron H_2^p) / sqrt(n)."""
    m0, p = factor(n)
    H = np.kron(small_hadamard(m0).astype(np.float64), _sylvester(p))
    return H / np.sqrt(n)


def random_signs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=n) * 2 - 1).astype(np.float32)


def seed_for(*parts) -> int:
    """Deterministic 31-bit seed from arbitrary hashable parts (stable across processes)."""
    import hashlib

    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


# ----------------------------------------------------------------------------- numpy reference

def fwd_np(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """x~ = H (sigma * x) along the last axis."""
    H = hadamard_matrix(x.shape[-1])
    return (x * sigma) @ H.T


def inv_np(y: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """y = tau * (H^T y~) along the last axis."""
    H = hadamard_matrix(y.shape[-1])
    return (y @ H) * tau


def rotate_weight_np(W: np.ndarray, tau: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """W' = (Hm diag(tau)) W (Hn diag(sigma))^T."""
    Hm = hadamard_matrix(W.shape[0])
    Hn = hadamard_matrix(W.shape[1])
    return Hm @ (tau[:, None] * W * sigma[None, :]) @ Hn.T


def unrotate_weight_np(Wr: np.ndarray, tau: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    Hm = hadamard_matrix(Wr.shape[0])
    Hn = hadamard_matrix(Wr.shape[1])
    return tau[:, None] * (Hm.T @ Wr @ Hn) * sigma[None, :]


# ----------------------------------------------------------------------------- torch helpers

class TorchHadamard:
    """Caches dense orthonormal Hadamard matrices as torch tensors per (n, device, dtype)."""

    _cache: dict = {}

    @classmethod
    def get(cls, n: int, device, dtype):
        import torch

        key = (n, str(device), dtype)
        if key not in cls._cache:
            cls._cache[key] = torch.tensor(hadamard_matrix(n), dtype=dtype, device=device)
        return cls._cache[key]


# Above this order the torch transforms use the Kronecker factors instead of a dense n x n matrix (Qwen3.8-27B's
# 17408 = 68 x 256 would need 1.2 GB fp32 per device plus 2.4 GB float64 to build, and ~54x the FLOPs).
DENSE_MAX = 4096


@lru_cache(maxsize=None)
def kron_factors(n: int) -> tuple[int, ...]:
    """Orders f1, f2, ... with H_n = H_f1 (x) H_f2 (x) ... (row-major index order): the small/Paley order m0, then
    Sylvester blocks of at most 256 (Sylvester H_2^p is H_2 (x) ... (x) H_2, so any split is the same matrix)."""
    m0, p = factor(n)
    fs = [m0] if m0 > 1 else []
    while p > 0:
        b = min(8, p)
        fs.append(2 ** b)
        p -= b
    return tuple(fs) or (1,)


def _small_t(f: int, device, dtype):
    key = ("small", f, str(device), dtype)
    c = TorchHadamard._cache
    if key not in c:
        import torch

        m0, p = factor(f)
        Hs = np.kron(small_hadamard(m0).astype(np.float64), _sylvester(p)) / np.sqrt(f)
        c[key] = torch.tensor(Hs, dtype=dtype, device=device)
    return c[key]


def _had_last(x, transpose: bool = False):
    """Torch: H x (or H^T x) applied to every row along the last axis of x [..., n]."""
    import torch

    n = x.shape[-1]
    if n <= DENSE_MAX:
        H = TorchHadamard.get(n, x.device, x.dtype)
        return x @ (H if transpose else H.T)
    fs = kron_factors(n)
    lead = x.shape[:-1]
    y = x.reshape(-1, n)
    R = y.shape[0]
    suffix = n
    for f in fs:
        suffix //= f
        M = _small_t(f, x.device, x.dtype)
        M = M.T if transpose else M
        if suffix == 1:     # last factor: plain matmul on rows
            y = (y.reshape(-1, f) @ M.T).reshape(R, n)
        else:               # factor axis as rows of [f, suffix] blocks: one broadcast matmul, no permute copies
            y = (M @ y.reshape(-1, f, suffix)).reshape(R, n)
    return y.reshape(*lead, n)


def fwd_t(x, sigma):
    """Torch: x~ = H (sigma * x) on the last axis (x: [..., n], sigma: [n])."""
    return _had_last(x * sigma.to(x.dtype))


def inv_t(y, tau):
    """Torch: y = tau * (H^T y~) on the last axis."""
    return _had_last(y, transpose=True) * tau.to(y.dtype)


def rotate_weight_t(W, tau, sigma):
    """Torch: W' = Hm diag(tau) W diag(sigma) Hn^T.  W: [..., m, n]."""
    M = _had_last(tau.to(W.dtype)[:, None] * W * sigma.to(W.dtype)[None, :])      # (.) Hn^T
    return _had_last(M.transpose(-1, -2)).transpose(-1, -2)                         # Hm (.)


def unrotate_weight_t(Wr, tau, sigma):
    M = _had_last(Wr, transpose=True)                                              # (.) Hn
    M = _had_last(M.transpose(-1, -2), transpose=True).transpose(-1, -2)            # Hm^T (.)
    return tau.to(Wr.dtype)[:, None] * M * sigma.to(Wr.dtype)[None, :]


def rotate_hessian_t(H, sigma):
    """H~ = V H V^T for the input-side rotation V = Hn diag(sigma)."""
    s = sigma.to(H.dtype)
    M = _had_last(s[:, None] * H * s[None, :])
    return _had_last(M.transpose(-1, -2)).transpose(-1, -2)
