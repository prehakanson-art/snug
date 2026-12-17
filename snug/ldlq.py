"""Hessian-aware BlockLDLQ driver for the trellis residual (QuIP/QTIP style).

With the proxy Hessian H = E[x x^T] (in the rotated input basis) the proxy loss is
tr((W_hat - W) H (W_hat - W)^T). Writing H = U D U^T with U block-unit-upper-triangular (blocks of
g = 32 columns = one trellis chunk) and D block diagonal, quantising column blocks left to right
with the feedback

    T_b = W_b + (W_{<b} - W_hat_{<b}) U'[<b, b]      (U' = U - I)

makes the total loss sum_b tr(eta_b D_b eta_b^T), where eta_b is the error of quantising T_b.
Each block of 32 columns is quantised for all rows (and all experts) in one Metal Viterbi dispatch,
4 rows x 32 columns per tail-biting tile. Within a block the trellis minimises plain MSE (the
D_b weighting inside a block is ignored, as in QTIP).
"""
from __future__ import annotations

import numpy as np
import torch

from . import trellis as tr

G = tr.CHUNK


def shrink_to_pool(Hsum: torch.Tensor, cnt, n0: float, Hbar: torch.Tensor | None = None) -> torch.Tensor:
    """Per-expert second moments from per-expert sums S_e over n_e routed tokens, in place:

        H_e = (S_e + n0 * Hbar) / (n_e + n0),   Hbar = sum_e S_e / sum_e n_e  (pooled over all routed pairs)

    i.e. n0 pseudo-tokens of the layer's pooled statistics are mixed into every expert. Rarely routed experts
    otherwise get noisy, rank-deficient Hessians that LDLQ over-fits (Qwen3-30B-A3B layer 24, 131k calibration
    tokens: held-out MoE error 0.0328 -> 0.0288 with n0 = 8192, coldest 20% of experts 0.143 -> 0.095).
    n0 = 0: plain per-expert means, identity for unused experts. Hbar: the pooled mean when Hsum holds only some of
    the layer's experts (chunked Hessians); computed from Hsum otherwise.
    """
    E, n, _ = Hsum.shape
    cnt = [float(c) for c in cnt]
    tot = sum(cnt)
    if n0 <= 0:
        Hbar = None
    elif Hbar is None:
        Hbar = Hsum.sum(0) / tot if tot > 0 else None
    for e in range(E):
        if Hbar is not None:
            Hsum[e] = (Hsum[e] + n0 * Hbar) / (cnt[e] + n0)
        elif cnt[e] > 0:
            Hsum[e] /= cnt[e]
        else:
            Hsum[e] = torch.eye(n, device=Hsum.device, dtype=Hsum.dtype)
    return Hsum


def damp(H: torch.Tensor, rel: float = 0.01) -> torch.Tensor:
    """H + rel * mean(diag(H)) * I (batched)."""
    d = H.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    eye = torch.eye(H.shape[-1], device=H.device, dtype=H.dtype)
    return H + rel * d[..., None, None] * eye


EXACT_MAX = 4096   # larger Hessians (dense 27B down_proj: 17408) are factored in float32 on their own device


def _block_udu_feedback_f32(Hb: torch.Tensor, g: int) -> torch.Tensor:
    """Same factorisation as block_udu_feedback, float32 on Hb's device, one matrix at a time, block column scaling
    vectorised (float64 on the CPU took 36 s and ~10 GB for n = 17408). Returned as float32 on the CPU."""
    n = Hb.shape[-1]
    nb = n // g
    outs = []
    for i in range(Hb.shape[0]):
        Hf = torch.flip(Hb[i].float(), [-2, -1])
        try:
            C = torch.linalg.cholesky(Hf)
        except (RuntimeError, NotImplementedError):
            C = torch.linalg.cholesky(Hf.cpu())
        del Hf
        Ub = torch.flip(C, [-2, -1]).reshape(nb, g, nb, g)          # upper triangular, H = Ut Ut^T
        del C
        idx = torch.arange(nb, device=Ub.device)
        Binv = torch.linalg.inv(Ub[idx, :, idx, :].cpu()).to(Ub.device)            # [nb, g, g]
        U = torch.einsum("aibj,bjk->aibk", Ub, Binv).reshape(n, n)
        del Ub, Binv
        U.diagonal().sub_(1.0)
        outs.append(U.cpu())
        del U
    return torch.stack(outs)


def block_udu_feedback(H: torch.Tensor, g: int = G, chunk: int = 16) -> torch.Tensor:
    """Return U' (block strictly upper, [.., n, n]) with H = (U'+I) D (U'+I)^T, D block diagonal.

    Uses the flip trick: chol(J H J) = C  =>  H = (J C J)(J C J)^T with J C J upper triangular.
    Then U = (J C J) B^{-1}, B = blockdiag of (J C J). Computed in float64 on the CPU in chunks of
    ``chunk`` matrices (bounded memory for 128-expert MoE layers); returned as float32 on the CPU.
    """
    squeeze = H.dim() == 2
    Hb = H[None] if squeeze else H
    n = Hb.shape[-1]
    nb = n // g
    if n > EXACT_MAX:
        out = _block_udu_feedback_f32(Hb, g)
        return out[0] if squeeze else out
    outs = []
    for s0 in range(0, Hb.shape[0], chunk):
        Hd = Hb[s0 : s0 + chunk].cpu().double()
        C = torch.linalg.cholesky(torch.flip(Hd, [-2, -1]))
        del Hd
        Ut = torch.flip(C, [-2, -1])  # upper triangular, H = Ut Ut^T
        del C
        Ub = Ut.reshape(-1, nb, g, nb, g)
        Binv = torch.linalg.inv(torch.stack([Ub[:, b, :, b, :] for b in range(nb)], dim=1))  # [c, nb, g, g]
        for b in range(nb):
            Ub[:, :, :, b, :] = Ub[:, :, :, b, :] @ Binv[:, b, None, :, :]
        U = Ub.reshape(-1, n, n)
        U.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        outs.append(U.float())
        del Ut, Ub, U, Binv
    out = torch.cat(outs)
    return out[0] if squeeze else out


def block_ldlq(
    R: torch.Tensor,
    H: torch.Tensor | None,
    scale: torch.Tensor,
    k: int,
    L: int = tr.DEFAULT_L,
    backend: str = "metal",
    window: int = 64,
    damp_rel: float = 0.01,
    progress=None,
    A: torch.Tensor | None = None,
):
    """Quantise residual R [E, m, n] with per-row scales scale [E, m] using BlockLDLQ.

    A: optional precomputed feedback matrices (block_udu_feedback(damp(H))) [E, n, n], e.g. shared by
    the gate and up projections of a layer.

    H: [E, n, n] proxy Hessians (rotated basis) or None for plain (non-Hessian) trellis coding.
    Returns (codes uint32 numpy [E, m, n/32, k], raw decoded values torch [E, m, n] (float32, same
    device as R)) such that W_hat_res = scale[..., None] * raw.
    """
    E, m, n = R.shape
    dev = R.device
    nb = n // G
    nch = nb
    Rf = R.float()
    s = scale.float().to(dev)
    if A is not None:
        A = A.to(dev)
    elif H is not None:
        A = block_udu_feedback(damp(H.float(), damp_rel)).to(dev)
    raw = torch.zeros(E, m, n, device=dev, dtype=torch.float32)
    codes = np.zeros((E, m, nch, k), dtype=np.uint32)
    err = torch.zeros(E, m, n, device=dev, dtype=torch.float32)  # W - W_hat for done blocks
    for b in range(nb):
        c0, c1 = b * G, (b + 1) * G
        T = Rf[:, :, c0:c1]
        if A is not None and b > 0:
            T = T + err[:, :, :c0] @ A[:, :c0, c0:c1]
        x = (T / s[..., None]).reshape(E * m, G)  # rows of 32
        # tiles: 4 consecutive rows of one expert x this chunk
        tiles = x.reshape(E * m // tr.TILE_ROWS, tr.TILE_ROWS * G).cpu().numpy()
        words, vals, _ = tr.quantize_tiles(tiles, k, L, backend=backend, window=window)
        codes[:, :, b, :] = words.reshape(E, m // tr.TILE_ROWS, tr.TILE_ROWS, k).reshape(E, m, k)
        v = torch.from_numpy(vals).to(dev).reshape(E, m, G)
        raw[:, :, c0:c1] = v
        err[:, :, c0:c1] = Rf[:, :, c0:c1] - v * s[..., None]
        if progress is not None:
            progress(b + 1, nb)
    return codes, raw


def proxy_loss(dW: torch.Tensor, H: torch.Tensor | None) -> torch.Tensor:
    """tr(dW H dW^T) per batch element (or ||dW||^2 if H is None)."""
    if H is None:
        return dW.pow(2).sum((-1, -2))
    return torch.einsum("emn,enk,emk->e", dW, H, dW)
