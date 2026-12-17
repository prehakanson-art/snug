"""Portable, fully parallel trellis decoder in torch (CUDA / ROCm / XPU / MPS / CPU).

Same bitstream and code as ``trellis.decode_ref`` (the numpy reference) and the Metal kernels, but with no
sequential loop: the L-bit state after step t is just the last ceil(L / (k*V)) step symbols folded together

    state_t = ( sum_j  sym[(t - j) mod T] << (k*V*j) )  &  (2^L - 1)

(the tile is tail-biting, so the index wraps inside the 128-weight tile). That makes decoding a handful of
shifted ORs plus one codebook gather per weight, which runs well on any torch device.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from . import trellis as tr


@lru_cache(maxsize=16)
def _codebooks(L: int, device: str):
    cb1 = torch.tensor(tr.codebook(L), device=device)
    cb2 = torch.tensor(tr.codebook2(L), device=device)
    return cb1, cb2


def _int_device(device) -> torch.device:
    """MPS has patchy int64 bit-op support; decode there on CPU, everything else in place."""
    d = torch.device(device)
    return torch.device("cpu") if d.type == "mps" else d


def decode(codes, k: int, m: int, n: int, L: int = tr.DEFAULT_L, device="cpu", dtype=torch.float16,
           row_chunk: int = 512) -> torch.Tensor:
    """Row-layout codes (flat or [m, n/32, k] uint32) -> raw code values C [m, n] on ``device``.

    Bit-exact with ``trellis.decode_ref``. ``row_chunk`` bounds the int64 temporaries (rows per pass).
    """
    nch = n // tr.CHUNK
    if isinstance(codes, np.ndarray):
        c = torch.from_numpy(np.ascontiguousarray(codes, dtype=np.uint32).view(np.int32).astype(np.int64))
    else:
        c = codes.to(torch.int64)
    c = (c & 0xFFFFFFFF).reshape(m, nch, k)
    V = tr.vdim(k)
    KS = k * V
    spc = tr.CHUNK // V
    TS = tr.TILE_ROWS * spc
    w = math.ceil(L / KS)
    mask = (1 << L) - 1
    idev = _int_device(device)
    cb1, cb2 = _codebooks(L, str(idev))
    shifts32 = torch.arange(32, device=idev, dtype=torch.int64)
    shiftsKS = torch.arange(KS, device=idev, dtype=torch.int64)
    out = torch.empty(m, n, dtype=dtype, device=device)
    step = max(tr.TILE_ROWS, (row_chunk // tr.TILE_ROWS) * tr.TILE_ROWS)
    for r0 in range(0, m, step):
        r1 = min(m, r0 + step)
        rows = r1 - r0
        cc = c[r0:r1].to(idev)
        bits = ((cc[..., None] >> shifts32) & 1).reshape(rows, nch, tr.CHUNK * k)
        sym = (bits.reshape(rows, nch, spc, KS) << shiftsKS).sum(-1)                   # [rows, nch, spc]
        seq = sym.reshape(rows // tr.TILE_ROWS, tr.TILE_ROWS, nch, spc).permute(0, 2, 1, 3)
        seq = seq.reshape(rows // tr.TILE_ROWS, nch, TS)                                 # tile sequences
        st = seq.clone()
        for j in range(1, w):
            st |= torch.roll(seq, shifts=j, dims=-1) << (KS * j)
        st &= mask
        v = cb1[st]
        if V == 2:
            v = torch.stack([v, cb2[st]], -1).reshape(*st.shape[:-1], TS * 2)
        v = v.reshape(rows // tr.TILE_ROWS, nch, tr.TILE_ROWS, tr.CHUNK).permute(0, 2, 1, 3).reshape(rows, n)
        out[r0:r1] = v.to(device=device, dtype=dtype)
    return out
