"""Portable torch runtime: runs a packed LittleBit-NL model on Linux / Windows / macOS, CUDA / ROCm / XPU / MPS / CPU.

Architecture code comes from ``transformers`` (so it covers whatever transformers supports: Qwen2/3/3.5/Next,
Llama, Mistral, DeepSeek, ...); Snug only supplies the weights.

Modes
-----
* ``packed`` -- coded linears stay compressed in memory as :class:`LBNLLinear` and are trellis-decoded on the fly
  each forward (memory ~ the packed size; speed limited by the decode, see ``snug estimate``). This is the
  low-memory reference runtime; a fused kernel (what ``snug agent`` is for) is the fast version of the same thing.
* ``dense``  -- coded linears are decoded once at load into ``dtype`` (memory ~ the bf16 model, fastest plain torch).
* ``auto``   -- packed when the architecture's tensor names line up one-to-one, else dense.

Architectures whose transformers implementation renames or fuses tensors on load (e.g. MoE experts fused into
``gate_up_proj`` in transformers 5) are loaded through a dequantised Hugging Face export instead
(``runs/<id>/hf-<dtype>/``, written once and reused), which lets transformers apply its own conversions.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import hadamard as had
from . import trellis_torch as tt
from .host import torch_device
from .unpack import CodedLinear, PackedModel, export_hf


# ----------------------------------------------------------------------------- packed linear

class LBNLLinear(nn.Module):
    """y = tau * H_m^T ( W' ( H_n (sigma * x) ) ),  W' = diag(scale) C + base,  C decoded from the trellis codes."""

    def __init__(self, cl: CodedLinear, device, dtype, cache_rotated: bool = False):
        super().__init__()
        self.k, self.m, self.n, self.L = cl.k, cl.m, cl.n, cl.L
        self.in_features, self.out_features = cl.n, cl.m
        codes = np.ascontiguousarray(cl.codes, dtype=np.uint32).view(np.int32)
        self.register_buffer("codes", torch.from_numpy(codes.copy()).to(device), persistent=False)
        self.register_buffer("scale", torch.from_numpy(np.asarray(cl.scale, np.float32)).to(device, dtype), persistent=False)
        self.register_buffer("sig_in", torch.from_numpy(np.asarray(cl.sig_in, np.float32)).to(device, dtype), persistent=False)
        self.register_buffer("sig_out", torch.from_numpy(np.asarray(cl.sig_out, np.float32)).to(device, dtype), persistent=False)
        self.base = None
        if cl.base is not None:
            from . import littlebit as lb

            b = cl.base
            Su = torch.from_numpy(lb.unpack_signs(b["sU"], b["r"]).astype(np.float32))
            Sv = torch.from_numpy(lb.unpack_signs(b["sV"], cl.n).astype(np.float32))
            u1, mid, v2 = (torch.from_numpy(np.asarray(b[x], np.float32)) for x in ("u1", "mid", "v2"))
            self.register_buffer("base_a", (u1[:, None] * Su * mid[None, :]).to(device, dtype), persistent=False)
            self.register_buffer("base_b", (Sv * v2[None, :]).to(device, dtype), persistent=False)
            self.base = True
        self.cache_rotated = cache_rotated
        self._W = None

    def rotated_weight(self, dtype) -> torch.Tensor:
        if self._W is not None:
            return self._W
        C = tt.decode(self.codes, self.k, self.m, self.n, self.L, device=self.codes.device, dtype=dtype)
        W = self.scale.to(dtype)[:, None] * C
        if self.base is not None:
            W = W + self.base_a.to(dtype) @ self.base_b.to(dtype)
        if self.cache_rotated:
            self._W = W
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = had.fwd_t(x, self.sig_in)
        y = xr @ self.rotated_weight(x.dtype).T
        return had.inv_t(y, self.sig_out)

    def extra_repr(self) -> str:
        return f"in={self.n}, out={self.m}, k={self.k}, packed"


# ----------------------------------------------------------------------------- model construction

@contextlib.contextmanager
def _params_on_meta():
    """Create parameters on the meta device (no memory, no init), keep buffers (RoPE tables) real."""
    old = nn.Module.register_parameter

    def reg(self, name, param):
        old(self, name, param)
        if param is not None and param.device.type != "meta":
            p = self._parameters[name]
            self._parameters[name] = nn.Parameter(p.to("meta"), requires_grad=False)

    nn.Module.register_parameter = reg
    try:
        yield
    finally:
        nn.Module.register_parameter = old


def _set_param(model: nn.Module, name: str, t: torch.Tensor) -> bool:
    mod_name, _, attr = name.rpartition(".")
    try:
        mod = model.get_submodule(mod_name)
    except AttributeError:
        return False
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
        return True
    if attr in mod._buffers:
        mod._buffers[attr] = t
        return True
    return False


def _replace_module(model: nn.Module, name: str, new: nn.Module) -> bool:
    parent_name, _, child = name.rpartition(".")
    try:
        parent = model.get_submodule(parent_name)
    except AttributeError:
        return False
    if not hasattr(parent, child):
        return False
    setattr(parent, child, new)
    return True


def default_dtype(device: str, n_params: float) -> torch.dtype:
    d = torch.device(device).type
    if d in ("cuda", "xpu"):
        return torch.bfloat16
    if d == "mps":
        return torch.float16
    return torch.float32 if n_params < 4e9 else torch.bfloat16


class TorchRunner:
    """The runner contract (see runtimes.py): tokenizer, logits(ids), generate(ids, ...)."""

    name = "torch"

    def __init__(self, run_or_dir, device: str = "auto", mode: str = "auto", dtype=None, em=None, log=None):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.log = log or (lambda m: None)
        self.pm = pm = PackedModel(run_or_dir)
        if pm.needs_external:
            raise NotImplementedError(
                "this pack reads tables from the original checkpoint at run time (Flash-Next n-gram embeddings); "
                "the torch runtime has no support for that yet -- use the MLX runtime on a Mac, or build a runtime "
                "plugin with `snug agent build`")
        self.device = torch_device(device)
        n_params = pm.arch.param_counts()["total"]
        self.dtype = dtype or default_dtype(self.device, n_params)
        self.tokenizer = AutoTokenizer.from_pretrained(str(pm.dir))
        cfg = AutoConfig.from_pretrained(str(pm.dir))
        self.mode = mode
        with _params_on_meta():
            model = AutoModelForCausalLM.from_config(cfg, dtype=self.dtype)
        expected = {n for n, _ in model.named_parameters(remove_duplicate=False)}
        probe = set(pm.top_state_dict().keys()) | set(pm.layer_state_dict(0, coded="packed").keys())
        missing = sorted(n for n in probe if n not in expected)
        if missing:
            self.log(f"transformers renames/fuses tensors for {cfg.model_type} ({missing[:3]} ...): loading through "
                     "a dequantised HF export")
            self.mode = "hf-export"
            self.model = self._load_export(AutoModelForCausalLM, em)
        else:
            self.mode = "packed" if mode in ("auto", "packed") else "dense"
            self.model = self._load_direct(model)
        self.model.eval()

    # ---------------------------------------------------------------- loaders
    def _load_direct(self, model):
        pm, dev, dt = self.pm, self.device, self.dtype
        t0 = time.time()
        for name, t in pm.top_state_dict(dtype=torch.float32).items():
            _set_param(model, name, t.to(dev, dt))
        for l in range(pm.n_layers):
            sd = pm.layer_state_dict(l, dtype=torch.float32, coded="packed" if self.mode == "packed" else "dense")
            for name, v in sd.items():
                if isinstance(v, CodedLinear):
                    ok = _replace_module(model, name[: -len(".weight")], LBNLLinear(v, dev, dt))
                else:
                    ok = _set_param(model, name, v.to(dev, dt) if v.is_floating_point() else v.to(dev))
                if not ok:
                    raise RuntimeError(f"could not place {name} in the transformers model")
            self.log(f"layer {l + 1}/{pm.n_layers} loaded")
        emb = model.get_input_embeddings()
        head = model.get_output_embeddings()
        if head is not None and head.weight.device.type == "meta":
            head.weight = emb.weight            # tied embeddings
        left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
        if left:
            raise RuntimeError(f"weights missing from the pack for this architecture: {left[:8]}")
        model.to(dev)                           # buffers (RoPE tables) created on CPU
        self.log(f"loaded in {time.time() - t0:.1f}s ({self.mode}, {dt}, {dev})")
        return model

    def _load_export(self, AutoModelForCausalLM, em):
        tag = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32"}[self.dtype]
        out = self.pm.dir.parent / f"hf-{tag}"
        if not (out / "SNUG_EXPORT.json").exists():
            self.log(f"writing dequantised export to {out} (once)")
            export_hf(self.pm.dir, out, dtype=tag, em=em)
        kw = dict(dtype=self.dtype)
        if torch.device(self.device).type == "cuda":
            kw["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(str(out), **kw)
        if "device_map" not in kw:
            model.to(self.device)
        return model

    # ---------------------------------------------------------------- runner API
    @torch.no_grad()
    def logits(self, ids: list[int]) -> torch.Tensor:
        """Full forward, no cache: [T, vocab] float32 on CPU."""
        x = torch.tensor([ids], device=self._in_dev)
        return self.model(input_ids=x, use_cache=False).logits[0].float().cpu()

    @property
    def _in_dev(self):
        return self.model.get_input_embeddings().weight.device

    @torch.no_grad()
    def generate(self, ids: list[int], max_new_tokens: int = 128, temperature: float = 0.0, top_p: float = 0.95,
                 stop_ids=()):
        """Yields (token_id, seconds) -- prefill first, then one token per step (KV / state cache)."""
        dev = self._in_dev
        # transformers >= 5.25 calls the KV/state cache `cache`; older versions `past_key_values`
        import inspect

        ck = "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"
        t0 = time.perf_counter()
        out = self.model(input_ids=torch.tensor([ids], device=dev), use_cache=True, logits_to_keep=1)
        pkv = getattr(out, ck)
        tok = _sample(out.logits[0, -1].float(), temperature, top_p)
        _sync(dev)
        t_prev = time.perf_counter()
        yield tok, t_prev - t0
        for _ in range(max_new_tokens - 1):
            if tok in stop_ids:
                return
            out = self.model(input_ids=torch.tensor([[tok]], device=dev), use_cache=True, **{ck: pkv})
            pkv = getattr(out, ck)
            tok = _sample(out.logits[0, -1].float(), temperature, top_p)
            now = time.perf_counter()
            yield tok, now - t_prev
            t_prev = now

    def memory_gb(self) -> float | None:
        d = torch.device(self.device).type
        if d == "cuda":
            return torch.cuda.max_memory_allocated() / 1e9
        if d == "mps":
            return torch.mps.driver_allocated_memory() / 1e9
        try:
            import psutil

            return psutil.Process().memory_info().rss / 1e9
        except Exception:
            return None


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, -1)
    if top_p < 1.0:
        sp, order = probs.sort(descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        sp = sp * keep
        return int(order[torch.multinomial(sp / sp.sum(), 1)])
    return int(torch.multinomial(probs, 1))
