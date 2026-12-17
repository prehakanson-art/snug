"""Apple-Silicon machine profiles for the t/s estimate.

The speed model in ``plan.py`` was calibrated on an **M1 Max** (32-core GPU): batch-1 matvec
kernels measured at ``TRELLIS_GWPS = 491`` Gweights/s (trellis decode, compute-bound),
``Q8_GWPS = 337`` (8-bit affine), and ``BW_GBPS = 370`` effective memory bandwidth. See the
mvbench results in the project notes.

Other Macs are scaled from that anchor:

* The trellis decode path is **compute-bound** on Apple Silicon, so its throughput scales with
  GPU-core count and a per-generation per-core factor (the M4 GPU core is meaningfully faster than
  the M1 one). It does *not* scale with memory bandwidth, which is why dropping trellis bits barely
  changes decode speed.
* The 8-bit path and the (small) weight-streaming term scale with memory bandwidth.

These are **estimates**. The only true number for a given Mac + build is ``snug bench`` after a
compression finishes. The base-M4 profile below lands 27B @ 2.25 bits at ~2-5 tok/s, bracketing the
~4-5 tok/s measured on a real base M4 (see RUN_ON_M4 notes in the source project).

Known specs: (effective memory bandwidth GB/s, max GPU cores, generation). The generation sets a
per-core compute factor relative to M1 (newer GPU cores do more matvec work per clock).
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass

# per-generation GPU per-core compute factor, relative to M1 (matvec-class throughput)
GEN_FACTOR = {1: 1.0, 2: 1.15, 3: 1.30, 4: 1.50}

# anchor: the M1 Max measurement the plan model was built on
_ANCHOR_CORES = 32
_ANCHOR_GEN = 1
_ANCHOR_TRELLIS_GWPS = 491.0
_ANCHOR_Q8_GWPS = 337.0
_ANCHOR_BW_GBPS = 370.0            # effective, measured (vs 400 theoretical on the M1 Max)
_BW_EFFICIENCY = _ANCHOR_BW_GBPS / 400.0   # apply the same realised/theoretical ratio elsewhere

# (theoretical peak memory bandwidth GB/s, GPU cores, generation). Where a chip ships in several
# GPU-core counts, the common high configuration is used; override with --machine or a custom entry.
CHIPS: dict[str, tuple[float, int, int]] = {
    "m1":        (68,  8,  1),
    "m1-pro":    (200, 16, 1),
    "m1-max":    (400, 32, 1),
    "m1-ultra":  (800, 64, 1),
    "m2":        (100, 10, 2),
    "m2-pro":    (200, 19, 2),
    "m2-max":    (400, 38, 2),
    "m2-ultra":  (800, 76, 2),
    "m3":        (100, 10, 3),
    "m3-pro":    (150, 18, 3),
    "m3-max":    (400, 40, 3),
    "m3-ultra":  (800, 80, 3),
    "m4":        (120, 10, 4),
    "m4-pro":    (273, 20, 4),
    "m4-max":    (546, 40, 4),
}

DEFAULT = "m4"   # the user's target laptop when detection fails


@dataclass
class Machine:
    name: str
    ram_gb: float
    gpu_cores: int
    bw_gbps: float          # effective bandwidth used by the speed model
    trellis_gwps: float
    q8_gwps: float
    ssd_gbps: float = 5.0
    detected: bool = False

    def summary(self) -> str:
        tag = "detected" if self.detected else "assumed"
        return (f"{self.name} ({tag}): {self.ram_gb:.0f} GB RAM, {self.gpu_cores}-core GPU, "
                f"~{self.bw_gbps:.0f} GB/s effective; trellis {self.trellis_gwps:.0f} Gw/s, "
                f"q8 {self.q8_gwps:.0f} Gw/s")

    def as_dict(self) -> dict:
        return dict(name=self.name, ram_gb=round(self.ram_gb, 1), gpu_cores=self.gpu_cores,
                    bw_gbps=round(self.bw_gbps, 0), trellis_gwps=round(self.trellis_gwps, 0),
                    q8_gwps=round(self.q8_gwps, 0), ssd_gbps=self.ssd_gbps, detected=self.detected)


def _from_spec(name: str, bw_theory: float, cores: int, gen: int, ram_gb: float, detected: bool) -> Machine:
    bw_eff = bw_theory * _BW_EFFICIENCY
    scale = (cores / _ANCHOR_CORES) * (GEN_FACTOR.get(gen, 1.0) / GEN_FACTOR[_ANCHOR_GEN])
    return Machine(
        name=name, ram_gb=ram_gb, gpu_cores=cores, bw_gbps=bw_eff,
        trellis_gwps=_ANCHOR_TRELLIS_GWPS * scale,
        q8_gwps=_ANCHOR_Q8_GWPS * scale,
        detected=detected,
    )


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


def _detect_ram_gb() -> float:
    v = _sysctl("hw.memsize")
    try:
        return int(v) / 1e9
    except Exception:
        return 16.0


def _detect_chip() -> tuple[str, int] | None:
    """Return (chip key in CHIPS, gpu_cores) for this Mac, or None."""
    brand = _sysctl("machdep.cpu.brand_string") or ""
    m = re.search(r"Apple (M\d)(\s*(Pro|Max|Ultra))?", brand, re.I)
    if not m:
        return None
    gen = m.group(1).lower()                       # m1..m4
    tier = (m.group(3) or "").lower()              # '', pro, max, ultra
    key = gen if not tier else f"{gen}-{tier}"
    # GPU core count from system_profiler (best effort)
    cores = CHIPS.get(key, (0, 0, 0))[1]
    try:
        out = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True,
                             text=True, timeout=15).stdout
        cm = re.search(r"Total Number of Cores:\s*(\d+)", out)
        if cm:
            cores = int(cm.group(1))
    except Exception:
        pass
    return key, cores


def profile(name: str | None = None, ram_gb: float | None = None) -> Machine:
    """Resolve a machine profile.

    name: a key in CHIPS (e.g. "m4", "m1-max") to force a profile; None auto-detects this Mac.
    ram_gb: override the RAM figure (defaults to the detected RAM, or 16 GB).
    """
    env = os.environ.get("SNUG_MACHINE")
    if name is None and env:
        name = env

    if name:
        key = name.strip().lower()
        if key not in CHIPS:
            raise SystemExit(f"unknown machine '{name}'. known: {', '.join(sorted(CHIPS))}")
        bw, cores, gen = CHIPS[key]
        rg = ram_gb if ram_gb is not None else _detect_ram_gb()
        return _from_spec(key, bw, cores, gen, rg, detected=False)

    det = _detect_chip()
    rg = ram_gb if ram_gb is not None else _detect_ram_gb()
    if det is None:
        bw, cores, gen = CHIPS[DEFAULT]
        return _from_spec(DEFAULT, bw, cores, gen, rg, detected=False)
    key, cores = det
    bw, _std_cores, gen = CHIPS.get(key, CHIPS[DEFAULT])
    cores = cores or _std_cores or CHIPS[DEFAULT][1]
    return _from_spec(key, bw, cores, gen, rg, detected=True)
