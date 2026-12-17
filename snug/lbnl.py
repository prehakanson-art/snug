"""LittleBit-NL linear compression: RHT incoherence + LittleBit binary low-rank base + trellis residual.

Encoded linear (all in the rotated basis W' = V_m W V_n^T):

    W'_hat = diag(u1) sign(U) diag(mid) sign(V) diag(v2)  +  diag(s) C

    C = trellis-decoded raw 3INST values (k bits/weight, codes frozen after encoding)
    s = per-row residual scale (fp16)

Runtime: y = tau * H_m^T ( W'_hat ( H_n (sigma * x) ) ).

Works batched over experts: every function takes [E, m, n].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import hadamard as had
from . import littlebit as lb
from . import ldlq
from . import trellis as tr


@dataclass
class LBNLConfig:
    k: int = 3                 # trellis bits per weight
    rank: int = 0              # LittleBit base rank (0 = no base)
    L: int = tr.DEFAULT_L
    itq_iters: int = 20
    scale_mult: float = 1.0    # residual scale = scale_mult * rms(row) / CODE_STD
    window: int = 64
    backend: str = "metal"
    use_hessian: bool = True
    damp: float = 0.01


@dataclass
class LBNLEncoded:
    """Batched encoded tensors (numpy / torch on CPU) for E experts of shape [m, n]."""
    k: int
    rank: int
    L: int
    codes: np.ndarray                  # uint32 [E, m, n/32, k]
    scale: torch.Tensor                # [E, m]  residual row scale (multiplies raw codes)
    raw: torch.Tensor                  # [E, m, n] decoded raw code values (float16)
    base: dict | None = None           # U [E,m,r], V [E,r,n] latents; u1 [E,m], mid [E,r], v2 [E,n]
    stats: dict = field(default_factory=dict)


def bits_per_weight(m: int, n: int, k: int, rank: int) -> float:
    return k + 16.0 / n + lb.base_bits(m, n, rank)


def compress(Wr: torch.Tensor, H: torch.Tensor | None, cfg: LBNLConfig, progress=None,
             A: torch.Tensor | None = None) -> tuple[LBNLEncoded, torch.Tensor]:
    """Compress rotated weights Wr [E, m, n] (float32, any device). H: rotated Hessians [E, n, n].

    Returns (encoded, W'_hat [E, m, n] float32 on Wr.device).
    """
    E, m, n = Wr.shape
    dev = Wr.device
    Wr = Wr.float()
    base = None
    if cfg.rank > 0:
        base = lb.init_base(Wr, cfg.rank, itq_iters=cfg.itq_iters)
        Wb = lb.base_weight(base)
    else:
        Wb = torch.zeros_like(Wr)
    R = Wr - Wb
    rms = R.pow(2).mean(-1).sqrt().clamp_min(1e-12)
    scale = cfg.scale_mult * rms / tr.code_std(cfg.L)
    codes, raw = ldlq.block_ldlq(
        R, H if cfg.use_hessian else None, scale, cfg.k, cfg.L, backend=cfg.backend, window=cfg.window,
        damp_rel=cfg.damp, progress=progress, A=A if cfg.use_hessian else None,
    )
    What = Wb + scale[..., None] * raw
    enc = LBNLEncoded(
        k=cfg.k, rank=cfg.rank, L=cfg.L, codes=codes, scale=scale.cpu(), raw=raw.half().cpu(),
        base={kk: v.cpu() for kk, v in base.items()} if base is not None else None,
    )
    dW = What - Wr
    enc.stats = dict(
        rel_mse=float((dW.pow(2).sum() / Wr.pow(2).sum().clamp_min(1e-20)).item()),
        base_rel_mse=float((R.pow(2).sum() / Wr.pow(2).sum().clamp_min(1e-20)).item()),
    )
    if H is not None:
        num = ldlq.proxy_loss(dW, H.float().to(dev)).sum()
        den = ldlq.proxy_loss(Wr, H.float().to(dev)).sum().clamp_min(1e-20)
        enc.stats["rel_proxy"] = float((num / den).item())
    return enc, What


def reconstruct(enc: LBNLEncoded, device="cpu") -> torch.Tensor:
    """W'_hat [E, m, n] float32 from an encoded batch (uses the stored decoded raw values)."""
    W = enc.scale.float().to(device)[..., None] * enc.raw.float().to(device)
    if enc.base is not None:
        W = W + lb.base_weight({k: v.float().to(device) for k, v in enc.base.items()})
    return W
