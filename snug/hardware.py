"""Hardware profiles for the tokens/s estimator (Apple, NVIDIA, AMD, Intel GPUs and plain CPUs).

Each profile: theoretical memory bandwidth (GB/s), FP32 vector TFLOPS, dense FP16 tensor TFLOPS, memory (GB), and
the kind of memory (``unified`` = the GPU uses system RAM, ``vram`` = dedicated). Figures are public spec-sheet
values, rounded -- good to ~10%. Speeds that come out of them are *estimates*; ``snug bench`` / ``snug verify``
record the real numbers and the estimator learns a per-machine correction from them (see calibration.py).

Apple chips reuse machine.py's table (scaled from the measured M1 Max kernels) so ``recommend`` numbers for Macs
stay exactly as before.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from . import host
from . import machine as mac


@dataclass
class HW:
    key: str
    name: str
    vendor: str            # apple | nvidia | amd | intel | cpu
    bw_gbps: float         # theoretical peak memory bandwidth
    fp32_tflops: float
    fp16_tflops: float     # dense tensor/matrix throughput (no sparsity)
    mem_gb: float          # VRAM, or system RAM for unified / CPU
    memory: str            # unified | vram | system
    gpu_cores: int = 0
    gen: int = 0
    detected: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


# key: (name, vendor, bw, fp32, fp16, mem, memory)
_DB = {
    # NVIDIA GeForce
    "rtx3060":   ("RTX 3060 12GB", "nvidia", 360, 12.7, 51, 12, "vram"),
    "rtx3070":   ("RTX 3070", "nvidia", 448, 20.3, 81, 8, "vram"),
    "rtx3080":   ("RTX 3080 10GB", "nvidia", 760, 29.8, 119, 10, "vram"),
    "rtx3090":   ("RTX 3090", "nvidia", 936, 35.6, 142, 24, "vram"),
    "rtx4060":   ("RTX 4060", "nvidia", 272, 15.1, 60, 8, "vram"),
    "rtx4060ti": ("RTX 4060 Ti 16GB", "nvidia", 288, 22.1, 88, 16, "vram"),
    "rtx4070":   ("RTX 4070", "nvidia", 504, 29.1, 117, 12, "vram"),
    "rtx4070ti": ("RTX 4070 Ti", "nvidia", 504, 40.1, 160, 12, "vram"),
    "rtx4080":   ("RTX 4080", "nvidia", 717, 48.7, 195, 16, "vram"),
    "rtx4090":   ("RTX 4090", "nvidia", 1008, 82.6, 330, 24, "vram"),
    "rtx5060ti": ("RTX 5060 Ti 16GB", "nvidia", 448, 23.7, 95, 16, "vram"),
    "rtx5070":   ("RTX 5070", "nvidia", 672, 30.9, 124, 12, "vram"),
    "rtx5070ti": ("RTX 5070 Ti", "nvidia", 896, 43.9, 176, 16, "vram"),
    "rtx5080":   ("RTX 5080", "nvidia", 960, 56.3, 225, 16, "vram"),
    "rtx5090":   ("RTX 5090", "nvidia", 1792, 104.8, 419, 32, "vram"),
    # NVIDIA data centre / workstation
    "t4":        ("Tesla T4", "nvidia", 320, 8.1, 65, 16, "vram"),
    "l4":        ("L4", "nvidia", 300, 30.3, 121, 24, "vram"),
    "a10":       ("A10", "nvidia", 600, 31.2, 125, 24, "vram"),
    "a100":      ("A100 80GB", "nvidia", 2039, 19.5, 312, 80, "vram"),
    "l40s":      ("L40S", "nvidia", 864, 91.6, 362, 48, "vram"),
    "rtx6000ada": ("RTX 6000 Ada", "nvidia", 960, 91.1, 364, 48, "vram"),
    "h100":      ("H100 SXM", "nvidia", 3350, 67, 989, 80, "vram"),
    "dgx-spark": ("DGX Spark (GB10)", "nvidia", 273, 31, 125, 128, "unified"),
    # AMD
    "rx7800xt":  ("Radeon RX 7800 XT", "amd", 624, 37.3, 75, 16, "vram"),
    "rx7900xtx": ("Radeon RX 7900 XTX", "amd", 960, 61.4, 123, 24, "vram"),
    "rx9070xt":  ("Radeon RX 9070 XT", "amd", 640, 48.7, 195, 16, "vram"),
    "mi300x":    ("Instinct MI300X", "amd", 5300, 163, 1307, 192, "vram"),
    "ryzen-ai-max": ("Ryzen AI Max+ 395 (Radeon 8060S)", "amd", 256, 29.7, 59, 128, "unified"),
    # Intel
    "arc-a770":  ("Arc A770 16GB", "intel", 560, 19.7, 79, 16, "vram"),
    "arc-b580":  ("Arc B580", "intel", 456, 13.7, 55, 12, "vram"),
    # CPUs (system RAM, typical desktop channel counts)
    "cpu-ddr4":  ("CPU, dual-channel DDR4-3200", "cpu", 51, 1.0, 1.0, 32, "system"),
    "cpu-ddr5":  ("CPU, dual-channel DDR5-5600", "cpu", 90, 1.5, 1.5, 32, "system"),
    "cpu-ddr5-quad": ("CPU, quad-channel DDR5 (HEDT)", "cpu", 180, 3.0, 3.0, 128, "system"),
    "cpu-server": ("Server CPU, 12-channel DDR5", "cpu", 460, 8.0, 8.0, 384, "system"),
}

# Apple fp32 TFLOPS anchor: M1 Max 32-core GPU ~ 10.4; fp16 matrix ~ same on M1-M3, 2x from M4-class tensor paths
_M1MAX_FP32 = 10.4


def _apple(key: str, ram_gb: float | None, detected: bool, cores: int | None = None) -> HW:
    bw, std_cores, gen = mac.CHIPS[key]
    cores = cores or std_cores
    scale = (cores / 32) * (mac.GEN_FACTOR.get(gen, 1.0) / mac.GEN_FACTOR[1])
    fp32 = _M1MAX_FP32 * scale
    return HW(key, f"Apple {key.upper().replace('-', ' ')}", "apple", bw, fp32, fp32, ram_gb or host.ram_gb(),
              "unified", cores, gen, detected)


def known() -> list[str]:
    return sorted(mac.CHIPS) + sorted(_DB)


def get(key: str, mem_gb: float | None = None) -> HW:
    k = key.strip().lower().replace(" ", "").replace("_", "-")
    if k in mac.CHIPS:
        return _apple(k, mem_gb, detected=False)
    if k not in _DB:
        m = match_name(key)
        if m is None:
            raise SystemExit(f"unknown machine {key!r}. known: {', '.join(known())}")
        k = m
    name, vendor, bw, fp32, fp16, mem, kind = _DB[k]
    return HW(k, name, vendor, bw, fp32, fp16, mem_gb or mem, kind)


def match_name(gpu_name: str) -> str | None:
    """'NVIDIA GeForce RTX 4090' -> 'rtx4090'; 'AMD Radeon RX 7900 XTX' -> 'rx7900xtx'."""
    s = gpu_name.lower()
    m = re.search(r"rtx\s*(\d{4})\s*(ti)?", s)
    if m:
        k = f"rtx{m.group(1)}{'ti' if m.group(2) else ''}"
        if k in _DB:
            return k
        if f"rtx{m.group(1)}" in _DB:
            return f"rtx{m.group(1)}"
    m = re.search(r"rx\s*(\d{4})\s*(xtx|xt)?", s)
    if m:
        k = f"rx{m.group(1)}{m.group(2) or ''}"
        if k in _DB:
            return k
    words = set(re.split(r"[\s\-_/]+", s))
    for k in ("h100", "a100", "l40s", "l4", "t4", "a10", "mi300x", "a770", "b580"):
        if k in words:
            return k if k in _DB else f"arc-{k}"
    if "gb10" in words or "spark" in words:
        return "dgx-spark"
    return None


def detect(mem_gb: float | None = None) -> HW:
    """This machine's profile (best effort)."""
    if host.is_apple_silicon():
        det = mac._detect_chip()
        if det and det[0] in mac.CHIPS:
            return _apple(det[0], mem_gb, detected=True, cores=det[1])
    for g in host.gpus():
        if g.vendor == "apple":
            continue
        k = match_name(g.name)
        if k:
            hw = get(k, mem_gb or (g.vram_gb or None))
            hw.detected = True
            return hw
        # unknown discrete GPU: generic mid-range profile, flagged in the name
        hw = HW("gpu-generic", f"{g.name} (unknown; generic profile)", g.vendor, 400, 20, 80, g.vram_gb or 8, "vram")
        hw.detected = True
        return hw
    ram = mem_gb or host.ram_gb()
    hw = get("cpu-ddr5", ram)
    hw.name = f"{host.cpu_name()} (assumed dual-channel DDR5)"
    hw.detected = True
    return hw


def resolve(name: str | None = None, mem_gb: float | None = None) -> HW:
    import os

    name = name or os.environ.get("SNUG_MACHINE")
    return get(name, mem_gb) if name else detect(mem_gb)
