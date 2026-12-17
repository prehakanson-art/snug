"""6-bit copy of Flash-Next's hashed n-gram embedding table (the PLE layer's ~320M x 160 BF16 rows, 102 GB).

Format (``ngram_q6.npy`` in the run's model dir): one uint8 numpy array [rows, 130], one row per table row, so a
lookup is one contiguous 130-byte read:
- bytes 0..9: 5 fp16 scales, one per group of 32 values;
- bytes 10..129: 160 6-bit codes c in 0..63 (value = (c - 32) * scale), packed 4 per 3 bytes little-endian
  (w = c0 | c1 << 6 | c2 << 12 | c3 << 18).
Symmetric with a per-group scale search (the absmax scale times 0.80..1.00, lowest squared error), 6.5 bits per
value: 41.6 GB. Measured on 200k sampled rows (runs/.exp/ngram_q6_formats.py): rel. RMSE 2.09%, mean cosine
0.99978 (Q8 g32: 0.53%; per-row 6-bit: 2.60%).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

G, Q = 32, 31
FILE = "ngram_q6.npy"
META = "ngram_q6.json"
SEARCH = np.linspace(0.80, 1.0, 11)


def group(dim: int) -> int:
    """32 values per scale (Flash-Next: dim 160); a narrower table (tests) uses one group per row."""
    assert dim % 4 == 0, dim
    return G if dim % G == 0 else dim


def row_bytes(dim: int) -> int:
    return 2 * (dim // group(dim)) + dim * 6 // 8


def quantize(x):
    """x float32 [n, dim] (numpy or mlx) -> uint8 numpy [n, row_bytes(dim)]. Uses MLX (GPU) for the arithmetic."""
    import mlx.core as mx

    x = mx.array(x, dtype=mx.float32)
    n, dim = x.shape
    g = group(dim)
    ng = dim // g
    xg = x.reshape(n, ng, g)
    amax = mx.abs(xg).max(-1, keepdims=True)
    best_s = best_e = None
    for f in SEARCH:
        s = (amax * float(f) / Q).astype(mx.float16).astype(mx.float32)     # the scale as stored
        s = mx.where(s > 0, s, mx.ones_like(s))
        c = mx.clip(mx.round(xg / s), -Q - 1, Q)
        e = ((c * s - xg) ** 2).sum(-1, keepdims=True)
        if best_s is None:
            best_s, best_e = s, e
        else:
            m = e < best_e
            best_s, best_e = mx.where(m, s, best_s), mx.where(m, e, best_e)
    codes = (mx.clip(mx.round(xg / best_s), -Q - 1, Q) + 32).astype(mx.uint32).reshape(n, dim // 4, 4)
    w = codes[..., 0] | (codes[..., 1] << 6) | (codes[..., 2] << 12) | (codes[..., 3] << 18)
    packed = mx.stack([w & 255, (w >> 8) & 255, (w >> 16) & 255], -1).astype(mx.uint8).reshape(n, -1)
    scales = mx.where(amax > 0, best_s, mx.zeros_like(best_s)).reshape(n, ng).astype(mx.float16)
    mx.eval(packed, scales)
    out = np.empty((n, row_bytes(dim)), np.uint8)
    out[:, : 2 * ng] = np.array(scales).view(np.uint8).reshape(n, 2 * ng)
    out[:, 2 * ng :] = np.array(packed)
    return out


def dequantize(b: np.ndarray, dim: int) -> np.ndarray:
    """uint8 [n, row_bytes(dim)] -> float32 [n, dim] (numpy)."""
    n = b.shape[0]
    g = group(dim)
    ng = dim // g
    scales = np.ascontiguousarray(b[:, : 2 * ng]).view(np.float16).astype(np.float32)          # [n, ng]
    p = b[:, 2 * ng :].reshape(n, dim // 4, 3).astype(np.uint32)
    w = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    c = np.stack([(w >> s) & 63 for s in (0, 6, 12, 18)], -1).reshape(n, ng, g).astype(np.float32) - 32.0
    return (c * scales[..., None]).reshape(n, dim)


def convert(table, out_dir: Path, block_rows: int = 1 << 20, log=print) -> Path:
    """Write ``ngram_q6.npy`` (+ ``ngram_q6.json``) for an arch.NgramTable. Resumable: finished blocks are listed in
    the json; a restart redoes only the rest."""
    out_dir = Path(out_dir)
    path, meta_p = out_dir / FILE, out_dir / META
    N, dim = int(table.starts[-1]), table.dim
    rb = row_bytes(dim)
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    if meta and (meta.get("rows") != N or meta.get("dim") != dim or not path.exists()):
        meta = None
    if meta is None:
        meta = dict(rows=N, dim=dim, group=group(dim), bits=6, row_bytes=rb, format="sym6-g32-fp16scale", done=[],
                    complete=False)
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(N, rb))
        del out
        meta_p.write_text(json.dumps(meta))
    if meta.get("complete"):
        return path
    out = np.load(path, mmap_mode="r+")
    done = set(meta["done"])
    blocks = range(0, N, block_rows)
    t0 = time.time()
    sq_err = sq_ref = 0.0
    for bi, s in enumerate(blocks):
        if s in done:
            continue
        e = min(N, s + block_rows)
        x = table.lookup_range(s, e)
        q = quantize(x)
        out[s:e] = q
        if bi % 16 == 0:                       # spot-check one block in 16
            y = dequantize(q, dim)
            sq_err += float(((y - x) ** 2).sum())
            sq_ref += float((x.astype(np.float64) ** 2).sum())
        done.add(s)
        if len(done) % 16 == 0 or e == N:
            out.flush()
            meta["done"] = sorted(done)
            meta_p.write_text(json.dumps(meta))
            dt = time.time() - t0
            frac = len(done) / len(blocks)
            log(f"  {len(done)}/{len(blocks)} blocks ({frac * 100:.0f}%), {dt:.0f} s"
                f"{', rel RMSE so far %.2f%%' % (100 * (sq_err / sq_ref) ** 0.5) if sq_ref else ''}")
    out.flush()
    del out
    meta.update(done=[], complete=True, rel_rmse_sampled=(sq_err / sq_ref) ** 0.5 if sq_ref else None)
    meta_p.write_text(json.dumps(meta))
    return path


class NgramTableQ6:
    """arch.NgramTable's interface (lookup_np / lookup) over ``ngram_q6.npy``. Rows are read with os.pread, not
    the memmap: page faults on one 41.6 GB mapping serialise across threads (32k cold rows, 24 threads: memmap
    1.2-1.4 s, pread 0.30 s; the BF16 table, 128 files: 0.55 s)."""

    def __init__(self, path: Path):
        path = Path(path)
        meta = json.loads((path.parent / META).read_text())
        if not meta.get("complete"):
            raise RuntimeError(f"{path} is not finished converting (lbmac ngram-q6)")
        self.q = np.load(path, mmap_mode="r")
        self.dim = int(meta["dim"])
        self.rb = self.q.shape[1]
        self.off0 = self.q.offset
        self.fd = os.open(path, os.O_RDONLY)
        self.starts = np.array([0, self.q.shape[0]])

    def __del__(self):
        try:
            os.close(self.fd)
        except Exception:
            pass

    def read_rows(self, flat: np.ndarray) -> np.ndarray:
        """Raw rows uint8 [n, row bytes] by pread."""
        rb, off0, fd = self.rb, self.off0, self.fd
        buf = bytearray(flat.size * rb)
        mv = memoryview(buf)
        for i, r in enumerate(flat.tolist()):
            mv[i * rb : (i + 1) * rb] = os.pread(fd, rb, off0 + r * rb)
        return np.frombuffer(buf, np.uint8).reshape(flat.size, rb)

    def lookup_np(self, rows: np.ndarray) -> np.ndarray:
        from .arch import NgramTable

        return NgramTable.lookup_np(self, rows)

    def _lookup_flat(self, flat: np.ndarray) -> np.ndarray:
        return dequantize(self.read_rows(flat), self.dim)

    def lookup(self, rows):
        import torch

        return torch.from_numpy(self.lookup_np(rows.cpu().numpy()))

    THREADS = 24
