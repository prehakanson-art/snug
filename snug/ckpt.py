"""Lazy access to HF safetensors checkpoints (single file or sharded with an index).

Tensors are read one at a time with safetensors' mmap-backed ``safe_open`` so a model far larger
than RAM can be processed layer by layer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from safetensors import safe_open

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
               "F8_E4M3": 1, "F8_E5M2": 1, "U32": 4}


class Checkpoint:
    def __init__(self, model_dir: str | os.PathLike):
        self.dir = Path(model_dir)
        cfg_path = self.dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"{cfg_path} not found")
        self.config = json.loads(cfg_path.read_text())
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            self.weight_map = dict(wm)
        else:
            files = sorted(self.dir.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"no safetensors in {self.dir}")
            self.weight_map = {}
            for f in files:
                with safe_open(str(f), "pt") as h:
                    for k in h.keys():
                        self.weight_map[k] = f.name
        self._handles: dict[str, object] = {}
        self._meta: dict[str, tuple[list[int], str]] = {}
        # original checkpoints of architectures with zero-centred RMSNorms (scale 1 + w, e.g. Qwen3.5) store w;
        # get() returns 1 + w (float32) so the rest of the engine sees plain RMSNorm weights. Packed LittleBit-NL
        # models already store 1 + w.
        self._zc = None
        if not (self.dir / "littlebit_nl.json").exists():
            from .arch import tensor_fixup

            self._zc = tensor_fixup(self.config)

    # ------------------------------------------------------------------ basic access
    def keys(self):
        return self.weight_map.keys()

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def files(self) -> list[Path]:
        return sorted({self.dir / f for f in self.weight_map.values()})

    def missing_files(self) -> list[Path]:
        return [f for f in self.files() if not f.exists()]

    def complete(self) -> bool:
        return not self.missing_files()

    def _h(self, name: str):
        fn = self.weight_map[name]
        if fn not in self._handles:
            self._handles[fn] = safe_open(str(self.dir / fn), "pt")
        return self._handles[fn]

    def meta(self, name: str) -> tuple[list[int], str]:
        if name not in self._meta:
            sl = self._h(name).get_slice(name)
            self._meta[name] = (list(sl.get_shape()), sl.get_dtype())
        return self._meta[name]

    def shape(self, name: str) -> list[int]:
        return self.meta(name)[0]

    def get(self, name: str, dtype=None, device="cpu"):
        t = self._h(name).get_tensor(name)
        if self._zc is not None and self._zc(name):
            t = t.float() + 1.0
        if dtype is not None:
            t = t.to(dtype)
        if device != "cpu":
            t = t.to(device)
        return t

    def memmap(self, name: str):
        """Read-only numpy memmap of a raw tensor (no copy; BF16 comes back as uint16 bit patterns). For tables far
        larger than RAM that are only gathered by row (Flash-Next's n-gram embedding)."""
        import numpy as np

        path = self.dir / self.weight_map[name]
        with open(path, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            hdr = json.loads(fh.read(n))
        ent = hdr[name]
        dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I64": np.int64}[ent["dtype"]]
        return np.memmap(path, dtype=dt, mode="r", offset=8 + n + ent["data_offsets"][0], shape=tuple(ent["shape"]))

    def disk_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.files() if f.exists())

    def tensor_bytes(self, name: str) -> int:
        shp, dt = self.meta(name)
        n = 1
        for s in shp:
            n *= s
        return n * DTYPE_BYTES.get(dt, 2)

    def close(self):
        self._handles.clear()
