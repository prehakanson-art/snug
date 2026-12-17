"""Runtime registry: which engine runs a packed model on this machine.

Built in
--------
* ``mlx``         Apple Silicon only. Snug's own MLX + Metal-kernel runtime (fastest; all Snug archs incl. Flash-Next).
* ``torch``       Anywhere. transformers architecture + packed LittleBit-NL linears (low memory, decode-bound).
* ``torch-dense`` Anywhere. Same, but coded weights decoded to bf16/fp16 once at load (more memory, faster).

Plugins
-------
Drop a ``.py`` file in ``snug/plugins/runtimes/`` (or ``~/.snug/runtimes/``) that defines::

    RUNTIME = dict(
        name="cuda-fused",                 # unique; used with --runtime
        description="Triton trellis matvec for Qwen3 dense",
        archs=["qwen3", "llama"],          # model_type values handled, or ["*"]
        platforms=["linux", "windows"],    # host.os_name() values, or ["*"]
        devices=["cuda"],                  # torch device types (or "mlx"), or ["*"]
        priority=50,                       # higher wins in --runtime auto (built-ins: mlx 100, torch 10, dense 5)
    )

    def available() -> tuple[bool, str]:   # optional: can it run here right now?
        ...

    def load(model_dir: str, device: str, **opts):
        return runner   # object with .tokenizer, .logits(ids) -> [T, V] float tensor,
                        # .generate(ids, max_new_tokens, temperature, top_p, stop_ids) -> yields (token, seconds)
                        # optional: .memory_gb()

A runtime is only trusted after ``snug verify --run R --runtime NAME`` passes (``snug agent`` does this loop).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import host

MLX_ARCHS = ["qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_text", "qwen4_exp", "qwen4_exp_text", "qwen4_moe",
             "qwen4_moe_text", "llama", "mistral", "qwen2"]


@dataclass
class RuntimeInfo:
    name: str
    description: str
    archs: list = field(default_factory=lambda: ["*"])
    platforms: list = field(default_factory=lambda: ["*"])
    devices: list = field(default_factory=lambda: ["*"])
    priority: int = 0
    source: str = "builtin"
    module: object = None

    def handles(self, model_type: str) -> bool:
        return "*" in self.archs or model_type in self.archs

    def available(self) -> tuple[bool, str]:
        if "*" not in self.platforms and host.os_name() not in self.platforms:
            return False, f"not for {host.os_name()}"
        dev = "mlx" if self.name == "mlx" else host.torch_device()
        if "*" not in self.devices and dev.split(":")[0] not in self.devices:
            return False, f"needs one of {self.devices} (this machine: {dev})"
        fn = getattr(self.module, "available", None)
        if fn is not None:
            try:
                return tuple(fn())
            except Exception as e:
                return False, f"available() failed: {e}"
        return True, ""

    def as_dict(self) -> dict:
        ok, why = self.available()
        return dict(name=self.name, description=self.description, archs=self.archs, platforms=self.platforms,
                    devices=self.devices, priority=self.priority, source=self.source, available=ok, reason=why)


# ----------------------------------------------------------------------------- built-ins

class _MLXRunner:
    name = "mlx"

    def __init__(self, model_dir, low_memory=None, **_):
        from .runtime.model import LBNLModel
        from transformers import AutoTokenizer

        self.model = LBNLModel(Path(model_dir), low_memory=low_memory)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.device = "mlx"

    def logits(self, ids):
        import mlx.core as mx
        import numpy as np
        import torch

        out = self.model(mx.array([ids], dtype=mx.int32), self.model.new_cache())
        return torch.from_numpy(np.array(out[0].astype(mx.float32)))

    def generate(self, ids, max_new_tokens=128, temperature=0.0, top_p=0.95, stop_ids=()):
        from .runtime.generate import generate

        yield from generate(self.model, ids, max_new_tokens, temperature, stop_ids)

    def memory_gb(self):
        import mlx.core as mx

        return mx.get_peak_memory() / 1e9


class _MLXModule:
    @staticmethod
    def available():
        return (True, "") if host.has_mlx() else (False, "needs Apple Silicon with the mlx package")

    @staticmethod
    def load(model_dir, device="mlx", **opts):
        return _MLXRunner(model_dir, **opts)


class _TorchModule:
    mode = "auto"

    @classmethod
    def load(cls, model_dir, device="auto", **opts):
        from .torchrt import TorchRunner

        return TorchRunner(model_dir, device=device, mode=cls.mode, **opts)


class _TorchDenseModule(_TorchModule):
    mode = "dense"


def _builtins() -> list[RuntimeInfo]:
    return [
        RuntimeInfo("mlx", "Snug MLX + Metal kernels (Apple Silicon)", MLX_ARCHS, ["macos"], ["mlx"], 100,
                    module=_MLXModule),
        RuntimeInfo("torch", "transformers + packed LittleBit-NL linears (any OS / device; low memory)", ["*"],
                    ["*"], ["*"], 10, module=_TorchModule),
        RuntimeInfo("torch-dense", "transformers + weights decoded to bf16/fp16 at load (more memory, faster)",
                    ["*"], ["*"], ["*"], 5, module=_TorchDenseModule),
    ]


def all_runtimes(refresh: bool = False) -> list[RuntimeInfo]:
    from . import plugins

    out = {r.name: r for r in _builtins()}
    for mod in plugins.load_modules("runtimes", refresh=refresh):
        spec = getattr(mod, "RUNTIME", None)
        if not isinstance(spec, dict) or "name" not in spec or not hasattr(mod, "load"):
            continue
        out[spec["name"]] = RuntimeInfo(
            spec["name"], spec.get("description", ""), list(spec.get("archs", ["*"])),
            list(spec.get("platforms", ["*"])), list(spec.get("devices", ["*"])), int(spec.get("priority", 50)),
            source=getattr(mod, "__snug_path__", "plugin"), module=mod)
    return sorted(out.values(), key=lambda r: -r.priority)


def get(name: str) -> RuntimeInfo:
    for r in all_runtimes():
        if r.name == name:
            return r
    raise SystemExit(f"unknown runtime {name!r}; known: {', '.join(r.name for r in all_runtimes())}")


def model_type_of(model_dir: Path) -> str:
    return json.loads((Path(model_dir) / "config.json").read_text()).get("model_type", "")


def pick(model_dir: Path, name: str | None = "auto") -> RuntimeInfo:
    if name and name != "auto":
        r = get(name)
        ok, why = r.available()
        if not ok:
            raise SystemExit(f"runtime {name} is not usable here: {why}")
        return r
    mt = model_type_of(model_dir)
    for r in all_runtimes():
        if r.handles(mt) and r.available()[0]:
            return r
    raise SystemExit(f"no runtime handles model_type {mt!r} on this machine")


def load(run_or_dir, runtime: str | None = "auto", device: str = "auto", **opts):
    """-> (RuntimeInfo, runner)."""
    from .unpack import model_dir

    md = model_dir(run_or_dir)
    r = pick(md, runtime)
    return r, r.module.load(str(md), device=device, **opts)
