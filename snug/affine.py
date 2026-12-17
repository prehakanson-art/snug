"""Affine (scale + bias per group) quantisation for the 'other' tensors (attention, embeddings, lm_head).

The stored layout is MLX's: ``uint32`` words holding a little-endian bitstream of ``bits``-wide codes
(row-major, 32/bits codes per word for 2/4/8 bits; codes straddle words for 3/5/6 bits), plus fp16
``scales`` and ``biases`` per group of ``group_size`` input columns, with ``w = q * scale + bias``.

On Apple Silicon with MLX installed, ``quantize`` uses ``mx.quantize`` so the arrays load straight into
``mlx.nn.QuantizedLinear``. Everywhere else (Linux, Windows, Intel Macs) the numpy path below writes the same
layout, and ``dequantize`` reads it without MLX -- that is what lets the torch runtime use packed models.
"""
from __future__ import annotations

import numpy as np
import torch

from .host import has_mlx


def pack_bits(q: np.ndarray, bits: int) -> np.ndarray:
    """codes [rows, cols] (0..2^bits-1) -> uint32 [rows, cols*bits/32] (LSB-first bitstream)."""
    rows, cols = q.shape
    assert (cols * bits) % 32 == 0, "columns * bits must be a multiple of 32"
    b = ((q.astype(np.uint32)[..., None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)
    by = np.packbits(b.reshape(rows, cols * bits), axis=-1, bitorder="little")
    return np.ascontiguousarray(by).view(np.uint32).reshape(rows, cols * bits // 32)


def unpack_bits(wq: np.ndarray, bits: int, cols: int | None = None) -> np.ndarray:
    """uint32 [..., words] -> codes [..., words*32/bits] (int64)."""
    wq = np.ascontiguousarray(wq, dtype=np.uint32)
    lead = wq.shape[:-1]
    by = wq.view(np.uint8).reshape(*lead, wq.shape[-1] * 4)
    b = np.unpackbits(by, axis=-1, bitorder="little")
    n = b.shape[-1] // bits
    q = b[..., : n * bits].reshape(*lead, n, bits).astype(np.int64)
    q = (q << np.arange(bits, dtype=np.int64)).sum(-1)
    return q if cols is None else q[..., :cols]


def quantize_np(w: np.ndarray, bits: int = 8, group_size: int = 64):
    """Portable affine quantiser (MLX layout). w [out, in] float -> (wq uint32, scales fp16, biases fp16)."""
    w = np.asarray(w, dtype=np.float32)
    out, inn = w.shape
    g = w.reshape(out, inn // group_size, group_size)
    n_bins = (1 << bits) - 1
    w_max = g.max(-1, keepdims=True)
    w_min = g.min(-1, keepdims=True)
    scale = np.maximum((w_max - w_min) / n_bins, 1e-7)
    # make the scale / bias exactly what fp16 storage will hold so codes round against the stored grid
    scale = scale.astype(np.float16).astype(np.float32)
    bias = w_min.astype(np.float16).astype(np.float32)
    q = np.clip(np.rint((g - bias) / scale), 0, n_bins).astype(np.int64)
    wq = pack_bits(q.reshape(out, inn), bits)
    return wq, scale[..., 0].astype(np.float16), bias[..., 0].astype(np.float16)


def dequantize_np(wq, scales, biases, group_size: int, bits: int) -> np.ndarray:
    """MLX-layout affine arrays -> float32 [out, in] (no MLX needed)."""
    scales = np.asarray(scales, dtype=np.float32)
    biases = np.asarray(biases, dtype=np.float32)
    cols = scales.shape[-1] * group_size
    q = unpack_bits(np.asarray(wq), bits, cols).astype(np.float32)
    lead = q.shape[:-1]
    q = q.reshape(*lead, cols // group_size, group_size)
    return (q * scales[..., None] + biases[..., None]).reshape(*lead, cols)


def dequantize_t(wq, scales, biases, group_size: int, bits: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    return torch.from_numpy(dequantize_np(wq, scales, biases, group_size, bits)).to(device=device, dtype=dtype)


def quantize(w: torch.Tensor, bits: int = 8, group_size: int = 64):
    """w [out, in] (torch, any device/dtype) -> (wq uint32, scales fp16, biases fp16) numpy, and the
    dequantised weight as a float32 torch tensor on w.device."""
    wn = w.detach().float().cpu().numpy()
    if has_mlx():
        import mlx.core as mx

        wm = mx.array(wn).astype(mx.float16)
        wq, sc, bi = mx.quantize(wm, group_size=group_size, bits=bits)
        deq = mx.dequantize(wq, sc, bi, group_size=group_size, bits=bits).astype(mx.float32)
        mx.eval(wq, sc, bi, deq)
        out = (np.array(wq), np.array(sc.astype(mx.float16)), np.array(bi.astype(mx.float16)))
        return out, torch.from_numpy(np.array(deq)).to(w.device)
    wq, sc, bi = quantize_np(wn.astype(np.float16).astype(np.float32), bits, group_size)
    deq = dequantize_np(wq, sc, bi, group_size, bits)
    return (wq, sc, bi), torch.from_numpy(deq).to(w.device)


def fp16(w: torch.Tensor) -> np.ndarray:
    return w.detach().float().cpu().numpy().astype(np.float16)
