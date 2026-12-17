"""Measured-vs-estimated speed log, so the tok/s estimator corrects itself on machines you actually use.

Every ``snug bench`` / ``snug verify`` appends one record (machine key, runtime, model class, the estimator's
mid-point, the measured decode tok/s) to ``~/.snug/calibration.json``. ``factor()`` returns the geometric mean of
measured/estimated for the same machine + runtime (dense and MoE kept apart when both exist), clamped to 0.2-5x.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .plugins import user_dir


def path() -> Path:
    return user_dir() / "calibration.json"


def load() -> list[dict]:
    try:
        return json.loads(path().read_text())
    except Exception:
        return []


MIN_PARAMS = 2e9     # smaller models are dominated by fixed per-layer overhead; they would skew the correction


def record(machine: str, runtime: str, model: str, moe: bool, estimated: float, measured: float,
           params: float | None = None, **extra) -> None:
    if not (estimated and measured) or estimated <= 0 or measured <= 0:
        return
    if params is not None and params < MIN_PARAMS:
        return
    recs = load()
    recs.append(dict(machine=machine, runtime=runtime, model=model, moe=bool(moe), estimated=float(estimated),
                     measured=float(measured), ts=time.time(), **extra))
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(recs[-500:], indent=1))


def factor(machine: str, runtime: str, moe: bool | None = None) -> tuple[float, int]:
    """(correction factor, number of measurements it is based on)."""
    recs = [r for r in load() if r["machine"] == machine and r["runtime"] == runtime]
    same = [r for r in recs if moe is None or r["moe"] == bool(moe)]
    use = same or recs
    if not use:
        return 1.0, 0
    g = math.exp(sum(math.log(r["measured"] / r["estimated"]) for r in use) / len(use))
    return max(0.2, min(5.0, g)), len(use)
