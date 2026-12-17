"""QTIP-style bitshift trellis quantizer ("3INST" computed codebook, L-bit state, k bits/weight).

Conventions (shared by the Python reference, the Metal Viterbi encoder and the Metal decoders):

* state update: ``s_t = ((s_{t-1} << k) | b_t) & (2^L - 1)``; decoded value ``v_t = code(s_t)``
* ``code(s)``: 3INST -- ``c = s*89226354 + 64248484; c = (c & 0x8FFF8FFF) ^ 0x3B603B60``;
  value = float(half(c & 0xFFFF)) + float(half(c >> 16)).  Raw std is CODE_STD (~1.2437).
* k=2 uses V=2 (QTIP-style vector trellis): every step shifts in 2k=4 bits and the state decodes to
  two weights, ``code(s)`` and ``code2(s)`` (one more LCG round before masking). k>=3 uses V=1.
  (With V=1, k=2 needs 16 m-values per thread in the Metal encoder, which exceeds the register
  budget of a 1024-thread threadgroup; V=2 has the same MSE within 1% -- see tests.)
* A *chunk* is 32 consecutive weights of one row; its symbols are packed LSB-first into k uint32
  words (symbol t occupies bits [t*k, t*k+k) of the 32k-bit chunk bitstream).
* A *tile* (one Viterbi sequence) is ``TILE_ROWS`` (=4) consecutive rows x one 32-column chunk,
  ordered row-major (T = 128 symbols). It is tail-biting: the state before the first symbol equals
  the state after the last symbol, i.e. it is the fold of the last ceil(L/k) symbols of row 3.
  The decoder for row r>0 of a tile continues from the state at the end of row r-1.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

CHUNK = 32
TILE_ROWS = 4
TILE_T = CHUNK * TILE_ROWS
DEFAULT_L = 16
_A = 89226354
_B = 64248484


@lru_cache(maxsize=8)
def codebook(L: int = DEFAULT_L) -> np.ndarray:
    """Raw 3INST code values for all 2^L states (float32)."""
    st = np.arange(1 << L, dtype=np.uint64)
    c = (st * np.uint64(_A) + np.uint64(_B)) & np.uint64(0xFFFFFFFF)
    c = (c & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    c = c.astype(np.uint32)
    lo = (c & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (c >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
    return lo + hi


@lru_cache(maxsize=8)
def codebook2(L: int = DEFAULT_L) -> np.ndarray:
    """Second value of a V=2 state."""
    st = np.arange(1 << L, dtype=np.uint64)
    c = (st * np.uint64(_A) + np.uint64(_B)) & np.uint64(0xFFFFFFFF)
    c = (c * np.uint64(_A) + np.uint64(_B)) & np.uint64(0xFFFFFFFF)
    c = (c & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    c = c.astype(np.uint32)
    lo = (c & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (c >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
    return lo + hi


def vdim(k: int) -> int:
    return 2 if k <= 2 else 1


@lru_cache(maxsize=8)
def code_std(L: int = DEFAULT_L) -> float:
    return float(codebook(L).astype(np.float64).std())


CODE_STD = code_std(DEFAULT_L)

# Empirical MSE (unit-variance Gaussian source, L=16, 4x32 tail-biting tiles, pass-1 window 64)
# used by the bit allocator as D(k). Measured with the Metal encoder on 4096 tiles.
GAUSS_MSE = {1: 0.30, 2: 0.0713, 3: 0.0184, 4: 0.00490, 5: 0.00142, 6: 0.00040}


def init_window(k: int, L: int = DEFAULT_L) -> int:
    """Number of trailing *steps* whose symbols determine the tail-biting initial state."""
    return math.ceil(L / (k * vdim(k)))


# ----------------------------------------------------------------------------- reference Viterbi

def viterbi_ref(x, k: int, L: int = DEFAULT_L, init=None, final=None):
    """Plain Viterbi over x [B, T] (raw code units, T multiple of V). Returns (states [B,T/V], cost [B]).

    init/final: optional LongTensor [B] constraining the state before step 0 / after the last step.
    """
    import torch

    V = vdim(k)
    KS = k * V
    B, T = x.shape
    TS = T // V
    xv = x.reshape(B, TS, V)
    S = 1 << L
    J = 1 << KS
    NL = S >> KS
    dev = x.device
    cbs = [torch.tensor(codebook(L), device=dev), torch.tensor(codebook2(L), device=dev)]
    if init is None:
        cost = torch.zeros(B, S, device=dev)
    else:
        cost = torch.full((B, S), 1e30, device=dev)
        cost[torch.arange(B, device=dev), init] = 0
    bps = []
    for t in range(TS):
        m, a = cost.view(B, J, NL).min(1)
        d = sum((xv[:, t, v : v + 1] - cbs[v][None, :]) ** 2 for v in range(V))
        cost = m.unsqueeze(-1).expand(B, NL, J).reshape(B, S) + d
        bps.append(a.to(torch.int16))
    ar = torch.arange(B, device=dev)
    if final is not None:
        s = final.clone()
        fc = cost[ar, final]
    else:
        fc, s = cost.min(1)
    states = torch.zeros(B, TS, dtype=torch.long, device=dev)
    for t in range(TS - 1, -1, -1):
        states[:, t] = s
        low = s >> KS
        j = bps[t][ar, low].long()
        s = (j << (L - KS)) | low
    return states, fc


def state_values(states, k: int, L: int = DEFAULT_L):
    """states [..., TS] -> decoded raw values [..., TS*V] (numpy or torch)."""
    V = vdim(k)
    is_np = isinstance(states, np.ndarray)
    if is_np:
        v1 = codebook(L)[states]
        if V == 1:
            return v1
        v2 = codebook2(L)[states]
        return np.stack([v1, v2], -1).reshape(*states.shape[:-1], -1)
    import torch

    cb1 = torch.tensor(codebook(L), device=states.device)
    v1 = cb1[states]
    if V == 1:
        return v1
    cb2 = torch.tensor(codebook2(L), device=states.device)
    return torch.stack([v1, cb2[states]], -1).reshape(*states.shape[:-1], -1)


def tailbite_ref(x, k: int, L: int = DEFAULT_L, window: int | None = None):
    """Two-pass approximate tail-biting Viterbi (QTIP style).

    Pass 1 runs unconstrained over a window of the circular sequence centred on the wrap point;
    the traced state at the wrap point fixes E. Pass 2 runs with start = end = E.
    Returns (step symbols [B,TS] long, values [B,T] float, cost [B]).
    """
    import torch

    V = vdim(k)
    B, T = x.shape
    TS = T // V
    W = TS if window is None else min(window // V, TS)
    pos = (torch.arange(W, device=x.device) + TS - W // 2) % TS
    xs = x.reshape(B, TS, V)[:, pos].reshape(B, W * V)
    st1, _ = viterbi_ref(xs, k, L)
    E = st1[:, W // 2 - 1]
    st2, fc = viterbi_ref(x, k, L, init=E, final=E)
    return st2 & ((1 << (k * V)) - 1), state_values(st2, k, L), fc


# ----------------------------------------------------------------------------- packing / decoding

def pack_symbols(sym: np.ndarray, k: int) -> np.ndarray:
    """Step symbols [..., 32/V] (each k*V bits) -> [..., k] uint32 (LSB-first bitstream)."""
    V = vdim(k)
    KS = k * V
    sym = np.asarray(sym, dtype=np.uint64)
    lead = sym.shape[:-1]
    assert sym.shape[-1] == CHUNK // V
    bits = ((sym[..., :, None] >> np.arange(KS, dtype=np.uint64)) & 1).reshape(*lead, CHUNK * k)
    bits = bits.reshape(*lead, k, 32)
    words = (bits << np.arange(32, dtype=np.uint64)).sum(-1)
    return words.astype(np.uint32)


def unpack_symbols(words: np.ndarray, k: int) -> np.ndarray:
    """[..., k] uint32 -> step symbols [..., 32/V] (int64)."""
    V = vdim(k)
    KS = k * V
    words = np.asarray(words, dtype=np.uint64)
    lead = words.shape[:-1]
    bits = ((words[..., :, None] >> np.arange(32, dtype=np.uint64)) & 1).reshape(*lead, CHUNK * k)
    bits = bits.reshape(*lead, CHUNK // V, KS)
    return (bits << np.arange(KS, dtype=np.uint64)).sum(-1).astype(np.int64)


def tiles_to_rows(tile_words: np.ndarray, m: int, nch: int, k: int) -> np.ndarray:
    """Tile-ordered words [m/4 * nch tiles (rb-major, then chunk), 4*k] -> row layout [m, nch, k]."""
    tw = tile_words.reshape(m // TILE_ROWS, nch, TILE_ROWS, k)
    return np.ascontiguousarray(tw.transpose(0, 2, 1, 3).reshape(m, nch, k))


def rows_to_tiles(codes: np.ndarray, k: int) -> np.ndarray:
    m, nch, _ = codes.shape
    return np.ascontiguousarray(
        codes.reshape(m // TILE_ROWS, TILE_ROWS, nch, k).transpose(0, 2, 1, 3).reshape(-1, TILE_ROWS * k)
    )


def decode_ref(codes: np.ndarray, k: int, L: int = DEFAULT_L) -> np.ndarray:
    """Decode row-layout codes [m, nch, k] uint32 into raw code values [m, nch*32] (float32)."""
    m, nch, kk = codes.shape
    assert kk == k and m % TILE_ROWS == 0
    V = vdim(k)
    KS = k * V
    spc = CHUNK // V  # steps per chunk
    sym = unpack_symbols(codes, k)  # [m, nch, spc]
    sym = sym.reshape(m // TILE_ROWS, TILE_ROWS, nch, spc).transpose(0, 2, 1, 3)  # [rb, nch, 4, spc]
    seq = sym.reshape(m // TILE_ROWS, nch, TILE_ROWS * spc).astype(np.uint64)
    TS = TILE_ROWS * spc
    mask = np.uint64((1 << L) - 1)
    st = np.zeros(seq.shape[:2], dtype=np.uint64)
    for t in range(TS - init_window(k, L), TS):
        st = ((st << np.uint64(KS)) | seq[..., t]) & mask
    states = np.zeros(seq.shape, dtype=np.int64)
    for t in range(TS):
        st = ((st << np.uint64(KS)) | seq[..., t]) & mask
        states[..., t] = st
    vals = state_values(states, k, L)  # [rb, nch, 128]
    vals = vals.reshape(m // TILE_ROWS, nch, TILE_ROWS, CHUNK).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(vals.reshape(m, nch * CHUNK)).astype(np.float32)


def weights_to_tiles(Wn, m: int, n: int):
    """[m, n] (torch or numpy) -> [m/4 * n/32, 128] tile sequences (rb-major, then chunk)."""
    nch = n // CHUNK
    return Wn.reshape(m // TILE_ROWS, TILE_ROWS, nch, CHUNK).swapaxes(1, 2).reshape(-1, TILE_T)


def tiles_to_weights(T, m: int, n: int):
    nch = n // CHUNK
    return T.reshape(m // TILE_ROWS, nch, TILE_ROWS, CHUNK).swapaxes(1, 2).reshape(m, n)


def quantize_tiles(x, k: int, L: int = DEFAULT_L, backend: str = "metal", window: int = 64):
    """Quantize tile sequences x [ntiles, 128] (raw code units, numpy float32).

    Returns (tile_words [ntiles, 4*k] uint32, values [ntiles, 128] float32, err [ntiles]).
    """
    from .host import has_mlx, torch_device

    if backend == "metal" and has_mlx():
        from . import kernels

        return kernels.viterbi_tiles(x, k, L, window=window)
    # portable path (Linux / Windows / Intel Mac, or backend="torch"): batched torch Viterbi on the best device
    import torch

    dev = torch_device()
    dev = "cpu" if dev == "mps" else dev
    xn = np.asarray(x, dtype=np.float32)
    V = vdim(k)
    TS = TILE_T // V
    NL = (1 << L) >> (k * V)
    per_tile = TS * NL * 2 + (1 << L) * 4 * 4       # backpointers + cost buffers, bytes
    budget = 2.0e9 if dev != "cpu" else 0.75e9
    B = max(1, int(budget // per_tile))
    W, VA, FC = [], [], []
    for i in range(0, xn.shape[0], B):
        xt = torch.from_numpy(xn[i : i + B]).to(dev)
        sym, vals, fc = tailbite_ref(xt, k, L, window=window)
        sym = sym.cpu().numpy().reshape(-1, TILE_ROWS, CHUNK // V)
        W.append(pack_symbols(sym, k).reshape(-1, TILE_ROWS * k))
        VA.append(vals.cpu().numpy().astype(np.float32))
        FC.append(fc.cpu().numpy())
    return np.concatenate(W), np.concatenate(VA), np.concatenate(FC)
