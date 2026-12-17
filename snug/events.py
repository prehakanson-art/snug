"""JSON Lines event emission (PROTOCOL.md) + periodic memory events."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import threading
import time
import traceback as tb
from pathlib import Path


def _clean(v):
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "item") and callable(v.item):
        try:
            return _clean(v.item())
        except Exception:
            return str(v)
    return v


class Emitter:
    """Writes events as JSON lines to stdout (json mode) and/or human text to stderr.

    If ``events_path`` is set, every event is also appended to that file (runs/<id>/events.jsonl).
    """

    def __init__(self, json_mode: bool = False):
        self.json_mode = json_mode
        self.events_path: Path | None = None
        self._lock = threading.Lock()
        self._mem_thread = None
        self._mem_stop = threading.Event()

    def attach_run(self, run_dir: Path):
        self.events_path = Path(run_dir) / "events.jsonl"

    def emit(self, type_: str, **fields):
        ev = {"type": type_, "ts": time.time()}
        ev.update(_clean(fields))
        line = json.dumps(ev, separators=(",", ":"))
        with self._lock:
            if self.json_mode:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            else:
                self._human(ev)
            if self.events_path is not None:
                try:
                    with open(self.events_path, "a") as f:
                        f.write(line + "\n")
                except OSError:
                    pass
        return ev

    QUIET_TYPES = {"recommendation", "host", "runtimes", "support", "estimate", "verify_result", "arch_check", "agent_done", "agent_log",
                   "chat_response", "kapitsa"}

    def _human(self, ev: dict):
        t = ev["type"]
        if t in self.QUIET_TYPES:      # commands that print their own human-readable table
            return
        rest = {k: v for k, v in ev.items() if k not in ("type", "ts")}
        if t == "log":
            msg = f"[{rest.get('level', 'info')}] {rest.get('message', '')}"
        elif t == "token":
            sys.stdout.write(rest.get("text", ""))
            sys.stdout.flush()
            return
        elif t == "progress":
            eta = rest.get("eta_s")
            msg = f"  {rest.get('stage')} layer={rest.get('layer')} {rest.get('done')}/{rest.get('total')}" + (
                f" eta={eta:.0f}s" if eta is not None else "")
        else:
            msg = f"{t}: " + json.dumps(rest, default=str)
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()

    def log(self, message: str, level: str = "info"):
        if self.json_mode:
            sys.stderr.write(f"[{level}] {message}\n")
            sys.stderr.flush()
        self.emit("log", level=level, message=message)

    def error(self, message: str, exc: BaseException | None = None):
        fields = {"message": message}
        if exc is not None:
            fields["traceback"] = "".join(tb.format_exception(type(exc), exc, exc.__traceback__))
        self.emit("error", **fields)

    # ------------------------------------------------------------------ memory
    def memory(self, path_for_disk: str | os.PathLike = "."):
        self.emit("memory", **memory_stats(path_for_disk))

    def start_memory_monitor(self, interval: float = 5.0, path_for_disk="."):
        if self._mem_thread is not None:
            return

        def run():
            while not self._mem_stop.wait(interval):
                try:
                    self.memory(path_for_disk)
                except Exception:
                    pass

        self._mem_stop.clear()
        self._mem_thread = threading.Thread(target=run, daemon=True)
        self._mem_thread.start()

    def stop_memory_monitor(self):
        if self._mem_thread is not None:
            self._mem_stop.set()
            self._mem_thread.join(timeout=2)
            self._mem_thread = None


def gpu_gb():
    """Metal memory in use (MLX active + torch MPS driver allocation), GB, or None."""
    total = 0.0
    known = False
    try:
        import mlx.core as mx

        total += mx.get_active_memory() / 1e9
        known = True
    except Exception:
        pass
    try:
        import torch

        if torch.backends.mps.is_available():
            total += torch.mps.driver_allocated_memory() / 1e9
            known = True
        elif torch.cuda.is_available():
            total += torch.cuda.memory_reserved() / 1e9
            known = True
    except Exception:
        pass
    return total if known else None


def footprint_gb() -> tuple[float, float] | None:
    """(current, lifetime peak) physical footprint of this process in GB on macOS, else None.

    This is Activity Monitor's "Memory" figure. Unlike RSS it leaves out clean pages of memory-mapped
    files: streaming a 57 GB checkpoint through safetensors' mmap pushes RSS up by the whole file over
    a run, although the OS can drop those pages at any time.
    """
    import ctypes
    import sys

    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        buf = (ctypes.c_uint64 * 64)()   # struct rusage_info_v4 (16-byte uuid, then uint64 fields)
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) != 0:
            return None
        return buf[2 + 7] / 1e9, buf[2 + 28] / 1e9   # ri_phys_footprint, ri_lifetime_max_phys_footprint
    except Exception:
        return None


def memory_stats(path_for_disk=".") -> dict:
    fp = footprint_gb()
    if fp is not None:
        mem, peak = fp
    else:
        import psutil

        mem, peak = psutil.Process().memory_info().rss / 1e9, None
    try:
        free = shutil.disk_usage(path_for_disk).free / 1e9
    except OSError:
        free = None
    return {"rss_gb": round(mem, 3), "peak_gb": None if peak is None else round(peak, 3),
            "gpu_gb": None if (g := gpu_gb()) is None else round(g, 3),
            "disk_free_gb": None if free is None else round(free, 1)}


class Progress:
    """Helper to emit `progress` events with a simple ETA, rate-limited."""

    def __init__(self, em: Emitter, stage: str, layer, total: int, min_interval: float = 1.0):
        self.em, self.stage, self.layer, self.total = em, stage, layer, total
        self.t0 = time.time()
        self.last = 0.0
        self.min_interval = min_interval

    def update(self, done: int, force: bool = False):
        now = time.time()
        if not force and done < self.total and now - self.last < self.min_interval:
            return
        self.last = now
        el = now - self.t0
        eta = (el / done * (self.total - done)) if done > 0 else None
        self.em.emit("progress", stage=self.stage, layer=self.layer, done=done, total=self.total, eta_s=eta)
