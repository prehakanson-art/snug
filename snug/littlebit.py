"""LittleBit binary low-rank base:  W_base = diag(u1) sign(U) diag(mid) sign(V) diag(v2).

``mid`` is LittleBit's ``u2 * v1`` merged into one r-vector. Initialisation follows LittleBit-2:
truncated SVD, Joint-ITQ rotation of the stacked factors [U; V^T] towards the binary hypercube,
rank-one decomposition of |U| and |V| for the scale vectors, followed by a few alternating
least-squares refinements of (mid, u1, v2) for the fixed sign patterns.

Sign matrices are packed 32 per uint32, LSB-first, bit = 1 for -1 (as in LittleBit's packer).
"""
from __future__ import annotations

import math

import numpy as np
import torch


def base_rank(m: int, n: int, bits: float, multiple: int = 32) -> int:
    """Largest rank (multiple of 32) whose storage is <= bits * m * n."""
    if bits <= 0:
        return 0
    r = (bits * m * n - 16 * (m + n)) / (m + n + 16)
    r = int(r // multiple) * multiple
    return max(0, min(r, (min(m, n) // multiple) * multiple))


def base_bits(m: int, n: int, r: int) -> float:
    if r <= 0:
        return 0.0
    return (r * (m + n) + 16 * (m + n + r)) / (m * n)


def _sign(x: torch.Tensor) -> torch.Tensor:
    s = torch.sign(x)
    return torch.where(s == 0, torch.ones_like(s), s)


def _batched_svd_lowrank(W: torch.Tensor, q: int, niter: int = 2):
    """Randomized SVD for batched W [E, m, n] -> U [E,m,q], S [E,q], V [E,n,q]."""
    E, m, n = W.shape
    g = torch.Generator(device="cpu").manual_seed(1234)
    omega = torch.randn(n, min(n, q + 8), generator=g).to(W.device, W.dtype)
    Y = W @ omega
    for _ in range(niter):
        Y = W @ (W.transpose(1, 2) @ Y)
        Y = _orth(Y)
    Q = _orth(Y)
    Bm = Q.transpose(1, 2) @ W  # [E, q+8, n]
    Ub, S, Vh = torch.linalg.svd(Bm.cpu().float(), full_matrices=False)
    Ub, S, Vh = Ub.to(W.device), S.to(W.device), Vh.to(W.device)
    U = Q @ Ub
    return U[..., :q], S[..., :q], Vh[:, :q, :].transpose(1, 2)


def _orth(Y: torch.Tensor) -> torch.Tensor:
    if Y.device.type == "mps":
        Q, _ = torch.linalg.qr(Y.cpu())
        return Q.to(Y.device)
    Q, _ = torch.linalg.qr(Y)
    return Q


def _polar(M: torch.Tensor) -> torch.Tensor:
    """Orthogonal polar factor of batched square M (via SVD on CPU)."""
    U, _, Vh = torch.linalg.svd(M.cpu().double())
    return (U @ Vh).to(M.device, M.dtype)


def joint_itq(U: torch.Tensor, V: torch.Tensor, iters: int = 20):
    """Joint ITQ: rotate R so sign([U;V^T] R) ~ [U;V^T] R. U [E,m,r], V [E,r,n]."""
    X = torch.cat([U, V.transpose(1, 2)], dim=1)  # [E, m+n, r]
    E, _, r = X.shape
    R = torch.eye(r, device=X.device, dtype=X.dtype).expand(E, r, r).clone()
    for _ in range(iters):
        B = _sign(X @ R)
        M = B.transpose(1, 2) @ X  # [E, r, r]
        # maximise tr(R^T M^T B ...) -> R = polar(M^T)
        R = _polar(M.transpose(1, 2))
    return U @ R, R.transpose(1, 2) @ V


def _rank_one(A: torch.Tensor):
    """Rank-one non-negative factorisation of A [E, p, q] (power iteration). -> a [E,p], b [E,q]."""
    b = A.mean(1)
    for _ in range(8):
        a = (A @ b.unsqueeze(-1)).squeeze(-1) / (b * b).sum(-1, keepdim=True).clamp_min(1e-20)
        b = (A.transpose(1, 2) @ a.unsqueeze(-1)).squeeze(-1) / (a * a).sum(-1, keepdim=True).clamp_min(1e-20)
    s = torch.sqrt(a.norm(dim=-1, keepdim=True) / b.norm(dim=-1, keepdim=True).clamp_min(1e-20))
    return a / s, b * s


def refine_scales(W, Su, Sv, u1, mid, v2, iters: int = 3):
    """Alternating least squares for (mid, u1, v2) with fixed signs. All batched [E, ...]."""
    for _ in range(iters):
        A = u1.unsqueeze(-1) * Su  # [E, m, r]
        B = Sv * v2.unsqueeze(1)  # [E, r, n]
        G = (A.transpose(1, 2) @ A) * (B @ B.transpose(1, 2))  # [E, r, r]
        rhs = torch.einsum("emr,emn,ern->er", A, W, B)
        G = G + 1e-6 * G.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True).unsqueeze(-1) * torch.eye(
            G.shape[-1], device=G.device, dtype=G.dtype
        )
        mid = torch.linalg.solve(G.cpu().double(), rhs.cpu().double().unsqueeze(-1)).squeeze(-1).to(W.device, W.dtype)
        P = Su @ (mid.unsqueeze(-1) * B)  # [E, m, n] = sign(U) diag(mid) sign(V) diag(v2)
        u1 = (W * P).sum(-1) / (P * P).sum(-1).clamp_min(1e-20)
        Q = (u1.unsqueeze(-1) * Su * mid.unsqueeze(1)) @ Sv  # [E, m, n] without v2
        v2 = (W * Q).sum(1) / (Q * Q).sum(1).clamp_min(1e-20)
    return u1, mid, v2


def init_base(W: torch.Tensor, r: int, itq_iters: int = 20, refine_iters: int = 3) -> dict:
    """Initialise the LittleBit base for W [E, m, n] (float32). Returns batched params.

    Returned latents are normalised to unit RMS (their sign is what matters; the STE window of
    the fine-tuning step is |x| < 1).
    """
    squeeze = W.dim() == 2
    if squeeze:
        W = W.unsqueeze(0)
    W = W.float()
    E, m, n = W.shape
    if r <= 0:
        raise ValueError("rank must be > 0")
    Ut, S, Vt = _batched_svd_lowrank(W, r)
    sq = S.clamp_min(0).sqrt()
    U = Ut * sq.unsqueeze(1)  # [E, m, r]
    V = sq.unsqueeze(-1) * Vt.transpose(1, 2)  # [E, r, n]
    if itq_iters > 0:
        U, V = joint_itq(U, V, itq_iters)
    u1, u2 = _rank_one(U.abs())
    v1, v2 = _rank_one(V.abs())
    mid = u2 * v1
    Su, Sv = _sign(U), _sign(V)
    if refine_iters > 0:
        u1, mid, v2 = refine_scales(W, Su, Sv, u1, mid, v2, refine_iters)
    Ul = U / U.pow(2).mean((1, 2), keepdim=True).sqrt().clamp_min(1e-20)
    Vl = V / V.pow(2).mean((1, 2), keepdim=True).sqrt().clamp_min(1e-20)
    out = dict(U=Ul, V=Vl, u1=u1, mid=mid, v2=v2)
    if squeeze:
        out = {k: v[0] for k, v in out.items()}
    return out


def base_weight(p: dict) -> torch.Tensor:
    """Materialise W_base from (possibly batched) params."""
    Su, Sv = _sign(p["U"]), _sign(p["V"])
    return (p["u1"].unsqueeze(-1) * Su * p["mid"].unsqueeze(-2)) @ (Sv * p["v2"].unsqueeze(-2))


# ----------------------------------------------------------------------------- packing

def pack_signs(S: np.ndarray) -> np.ndarray:
    """Sign matrix [..., rows, cols] (+-1 or real; negative -> bit 1) -> uint32 [..., rows, ceil(cols/32)]."""
    S = np.asarray(S)
    *lead, rows, cols = S.shape
    words = math.ceil(cols / 32)
    bits = (S < 0).astype(np.uint64)
    pad = words * 32 - cols
    if pad:
        bits = np.concatenate([bits, np.zeros((*lead, rows, pad), dtype=np.uint64)], axis=-1)
    bits = bits.reshape(*lead, rows, words, 32)
    return (bits << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)


def unpack_signs(P: np.ndarray, cols: int) -> np.ndarray:
    """Inverse of pack_signs -> float32 +-1 [..., rows, cols]."""
    P = np.asarray(P, dtype=np.uint64)
    *lead, rows, words = P.shape
    bits = (P[..., None] >> np.arange(32, dtype=np.uint64)) & 1
    bits = bits.reshape(*lead, rows, words * 32)[..., :cols]
    return (1.0 - 2.0 * bits).astype(np.float32)
