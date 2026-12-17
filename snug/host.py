"""Where Snug is running: OS, CPU, RAM, GPU(s) and which compute backends are usable.

Works on macOS, Linux and Windows. Nothing here needs MLX or a GPU; every probe is best effort and
falls back quietly (an unknown GPU just means the estimator uses a generic profile).

Backends, in the order ``best_backend()`` prefers them:

* ``mlx``   -- Apple Silicon + the ``mlx`` package: Snug's fastest runtime (custom Metal kernels)
* ``cuda``  -- NVIDIA (or AMD via a ROCm build of torch, which also reports as ``cuda``)
* ``xpu``   -- Intel GPUs through torch
* ``mps``   -- Apple GPU through torch (when MLX is missing)
* ``cpu``   -- anything else
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from functools import lru_cache


def os_name() -> str:
    s = platform.system().lower()
    return {"darwin": "macos", "windows": "windows", "linux": "linux"}.get(s, s)


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")


@lru_cache(maxsize=1)
def has_mlx() -> bool:
    if not is_apple_silicon() or os.environ.get("SNUG_NO_MLX"):
        return False
    try:
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().total / 1e9
    except Exception:
        pass
    if platform.system() == "Darwin":
        v = _run(["sysctl", "-n", "hw.memsize"])
        if v.isdigit():
            return int(v) / 1e9
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except Exception:
        pass
    return 16.0


def cpu_name() -> str:
    sysname = platform.system()
    if sysname == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    if sysname == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    if sysname == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        if out:
            return out.splitlines()[0].strip()
    return platform.processor() or platform.machine()


@dataclass
class GPU:
    vendor: str          # nvidia | amd | intel | apple
    name: str
    vram_gb: float       # 0 = shares system RAM (Apple / iGPU)
    index: int = 0


def _torch():
    try:
        import torch

        return torch
    except Exception:
        return None


@lru_cache(maxsize=1)
def gpus() -> tuple[GPU, ...]:
    out: list[GPU] = []
    torch = _torch()
    if torch is not None:
        try:
            if torch.cuda.is_available():
                vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
                for i in range(torch.cuda.device_count()):
                    p = torch.cuda.get_device_properties(i)
                    out.append(GPU(vendor, p.name, p.total_memory / 1e9, i))
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                for i in range(torch.xpu.device_count()):
                    p = torch.xpu.get_device_properties(i)
                    out.append(GPU("intel", p.name, getattr(p, "total_memory", 0) / 1e9, i))
        except Exception:
            pass
    if not out and shutil.which("nvidia-smi"):
        txt = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        for i, line in enumerate(txt.splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                try:
                    out.append(GPU("nvidia", parts[0], float(parts[1]) / 1024, i))
                except ValueError:
                    pass
    if not out and shutil.which("rocm-smi"):
        txt = _run(["rocm-smi", "--showproductname"])
        m = re.search(r"Card series:\s*(.+)", txt)
        if m:
            out.append(GPU("amd", m.group(1).strip(), 0.0, 0))
    if not out and is_apple_silicon():
        out.append(GPU("apple", cpu_name(), 0.0, 0))
    return tuple(out)


def torch_device(pref: str | None = None) -> str:
    """Best torch device string: explicit pref / $SNUG_DEVICE, else cuda > xpu > mps > cpu."""
    if pref in (None, "", "auto"):
        pref = os.environ.get("SNUG_DEVICE")
    if pref and pref != "auto":
        return pref
    torch = _torch()
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def best_backend() -> str:
    return "mlx" if has_mlx() else torch_device()


@dataclass
class HostInfo:
    os: str
    arch: str
    python: str
    cpu: str
    ram_gb: float
    gpus: list = field(default_factory=list)
    mlx: bool = False
    torch_device: str = "cpu"
    best_backend: str = "cpu"

    def as_dict(self) -> dict:
        return asdict(self)


def info() -> HostInfo:
    return HostInfo(
        os=os_name(), arch=platform.machine(), python=platform.python_version(), cpu=cpu_name(),
        ram_gb=round(ram_gb(), 1), gpus=[asdict(g) for g in gpus()], mlx=has_mlx(),
        torch_device=torch_device(), best_backend=best_backend(),
    )
