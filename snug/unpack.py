"""Read a packed LittleBit-NL model (``runs/<id>/model/``) anywhere -- no MLX, no Metal.

``PackedModel`` turns the packed tensors back into weights named exactly like the **original Hugging Face
checkpoint** (``model.layers.3.mlp.gate_proj.weight`` ...). Everything else builds on that:

* the torch runtime fills a ``transformers`` model with them (any architecture transformers knows),
* ``snug export-hf`` writes them as a plain safetensors checkpoint (bf16/fp16) for other tools,
* ``snug verify`` uses them as the ground truth a runtime must match.

The math (see ``reference.py``): ``W' = diag(scale) C (+ binary low-rank base)`` in the rotated basis, with C the
trellis-decoded codes; ``W = diag(tau) Hm^T W' Hn diag(sigma)`` back in the original basis.
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import load_file

from . import hadamard as had
from . import littlebit as lb
from . import trellis as tr
from . import trellis_torch as tt
from .affine import dequantize_t
from .arch import get_arch

TOKENIZER_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
                   "tokenizer.model", "preprocessor_config.json")


def model_dir(run_or_dir: str | os.PathLike) -> Path:
    """Accept runs/<id>, a run id, or the model/ folder itself."""
    p = Path(run_or_dir)
    if (p / "littlebit_nl.json").exists():
        return p
    if (p / "model" / "littlebit_nl.json").exists():
        return p / "model"
    from . import runs

    rd = runs.run_dir(str(run_or_dir))
    if (rd / "model" / "littlebit_nl.json").exists():
        return rd / "model"
    raise FileNotFoundError(f"no packed model at {run_or_dir} (expected littlebit_nl.json)")


@dataclass
class CodedLinear:
    """One LittleBit-NL linear, still packed. ``decode_rotated`` / ``dense`` unpack it on any torch device."""
    codes: np.ndarray        # uint32, row layout flattened
    k: int
    m: int
    n: int
    scale: np.ndarray        # [m] fp16
    sig_in: np.ndarray       # [n] +-1
    sig_out: np.ndarray      # [m] +-1
    L: int = 16
    base: dict | None = None  # r, sU, sV, u1, mid, v2

    def decode_rotated(self, device="cpu", dtype=torch.float32) -> torch.Tensor:
        C = tt.decode(self.codes, self.k, self.m, self.n, self.L, device=device, dtype=torch.float32)
        Wr = torch.from_numpy(np.asarray(self.scale, np.float32)).to(device)[:, None] * C
        if self.base is not None:
            b = self.base
            Su = torch.from_numpy(lb.unpack_signs(b["sU"], b["r"]).astype(np.float32)).to(device)
            Sv = torch.from_numpy(lb.unpack_signs(b["sV"], self.n).astype(np.float32)).to(device)
            u1, mid, v2 = (torch.from_numpy(np.asarray(b[x], np.float32)).to(device) for x in ("u1", "mid", "v2"))
            Wr = Wr + (u1[:, None] * Su * mid[None, :]) @ (Sv * v2[None, :])
        return Wr.to(dtype)

    def dense(self, device="cpu", dtype=torch.float32) -> torch.Tensor:
        """Weight in the original basis, [m, n]."""
        Wr = self.decode_rotated(device, torch.float32)
        tau = torch.from_numpy(np.asarray(self.sig_out, np.float32)).to(device)
        sigma = torch.from_numpy(np.asarray(self.sig_in, np.float32)).to(device)
        return had.unrotate_weight_t(Wr, tau, sigma).to(dtype)

    @property
    def bits_per_weight(self) -> float:
        return self.k + 16.0 / self.n


class PackedModel:
    def __init__(self, run_or_dir):
        self.dir = model_dir(run_or_dir)
        self.meta = json.loads((self.dir / "littlebit_nl.json").read_text())
        self.config = json.loads((self.dir / "config.json").read_text())
        self.arch = get_arch(self.config)
        self.L = self.meta["trellis"]["L"]
        o = self.meta["other"]
        self.gs, self.bits = o["group_size"], o["bits"]
        ssd = self.meta["files"].get("ssd")
        self._ssd = safe_open(str(self.dir / ssd), "np") if ssd else None
        self._source = None
        if self.meta.get("external_source"):
            from .ckpt import Checkpoint

            src = self.meta["external_source"]
            if Path(src).exists():
                self._source = Checkpoint(src)

    # ------------------------------------------------------------------ raw access
    @property
    def n_layers(self) -> int:
        return self.arch.n_layers

    def layer_file(self, l: int) -> dict:
        return load_file(str(self.dir / f"layer_{l:03d}.safetensors"))

    def ssd(self, name: str) -> np.ndarray:
        return self._ssd.get_tensor(name)

    # ------------------------------------------------------------------ coded linears
    def coded_linears(self, l: int, W: dict | None = None) -> dict[str, CodedLinear]:
        """{original checkpoint name: CodedLinear} for every LittleBit-NL coded linear of layer l."""
        a = self.arch
        W = self.layer_file(l) if W is None else W
        lm = self.meta["layers"][l]
        out: dict[str, CodedLinear] = {}
        coded_mix = lm.get("mixer", {})
        for s in a.attn_specs(l):
            if s.proj in coded_mix:
                pm = coded_mix[s.proj]
                b = s.name[: -len(".weight")]
                out[s.name] = CodedLinear(W[b + ".codes"], int(pm["k"][0]), pm["m"], pm["n"], W[b + ".scale"][0],
                                          W[b + ".sig_in"], W[b + ".sig_out"], self.L)
        moe = lm["moe"]
        mp = a.layer_prefix(l) + ("mlp.experts." if moe else "mlp.")
        slot, E = lm["slot"], lm["num_experts"]
        for proj in ("gate", "up", "down"):
            pm = lm["proj"][proj]
            m, n, r = pm["m"], pm["n"], pm["rank"]
            q = mp + proj + "."
            sig_in, sig_out = W[q + "sig_in"], W[q + "sig_out"]
            # sign vectors may be stored once per group or per expert
            for e in range(E):
                k = int(pm["k"][e])
                si = sig_in[e] if sig_in.ndim == 2 else sig_in
                so = sig_out[e] if sig_out.ndim == 2 else sig_out
                if slot[e] >= 0:
                    s_ = slot[e]
                    off = int(W[q + "code_off"][s_])
                    codes = W[q + "codes"][off : off + m * (n // tr.CHUNK) * k]
                    scale = W[q + "scale"][s_]
                    base = dict(r=r, **{x: W[q + x][s_] for x in ("sU", "sV", "u1", "mid", "v2")}) if r > 0 else None
                else:
                    t = f"L{l}.E{e}.{proj}."
                    codes, scale = self.ssd(t + "codes"), self.ssd(t + "scale")
                    base = dict(r=r, **{x: self.ssd(t + x) for x in ("sU", "sV", "u1", "mid", "v2")}) if r > 0 else None
                name = (a.expert_specs(l, e) if moe else a.mlp_specs(l))
                name = next(s.name for s in name if s.proj == proj)
                out[name] = CodedLinear(codes, k, m, n, scale, si, so, self.L, base)
        return out

    # ------------------------------------------------------------------ dense state dicts (original names)
    def top_state_dict(self, device="cpu", dtype=torch.float32) -> dict[str, torch.Tensor]:
        a = self.arch
        top = load_file(str(self.dir / "model.safetensors"))
        o = self.meta["other"]
        em, hm = self.meta.get("embed", o), self.meta.get("lm_head", o)
        sd = {}
        e = "model.embed_tokens."
        sd[a.embed_name] = dequantize_t(top[e + "weight"], top[e + "scales"], top[e + "biases"], em["group_size"],
                                        em["bits"], device, dtype)
        if "lm_head.weight" in top:
            sd[a.lm_head_name] = dequantize_t(top["lm_head.weight"], top["lm_head.scales"], top["lm_head.biases"],
                                              hm["group_size"], hm["bits"], device, dtype)
        for n_ in a.final_names().values():
            sd[n_] = torch.from_numpy(top[n_].astype(np.float32)).to(device=device, dtype=dtype)
        return sd

    def layer_state_dict(self, l: int, device="cpu", dtype=torch.float32, coded: str = "dense") -> dict:
        """Layer l with original checkpoint names.

        coded="dense": coded linears decoded to dense weights; "packed": left as CodedLinear objects; "skip": omitted.
        """
        a = self.arch
        W = self.layer_file(l)
        lm = self.meta["layers"][l]
        p = a.layer_prefix(l)
        sd: dict = {}
        cl = self.coded_linears(l, W)
        coded_names = set(cl)
        for s in a.attn_specs(l):
            if s.name in coded_names:
                continue
            b = s.name[: -len(".weight")]
            sd[s.name] = dequantize_t(W[b + ".weight"], W[b + ".scales"], W[b + ".biases"], self.gs, self.bits,
                                      device, dtype)
        for n_ in a.small_tensors(l):
            if n_ in W:
                sd[n_] = torch.from_numpy(W[n_].astype(np.float32)).to(device=device, dtype=dtype)
        for n_ in a.int_tensors(l):
            if n_ in W:
                sd[n_] = torch.from_numpy(W[n_]).to(device)
        if lm["moe"]:
            rs = a.router_spec(l)
            sd[rs.name] = torch.from_numpy(W[rs.name].astype(np.float32)).to(device=device, dtype=dtype)
        # any other fp16 tensor stored under its own checkpoint name (arch-specific extras)
        mp = p + ("mlp.experts." if lm["moe"] else "mlp.")
        for n_, v in W.items():
            if n_ in sd or n_.startswith(mp) or not n_.startswith(p) or v.dtype != np.float16:
                continue
            if any(n_.endswith(x) for x in (".scale", ".sig_in", ".sig_out", ".scales", ".biases")):
                continue
            sd[n_] = torch.from_numpy(v.astype(np.float32)).to(device=device, dtype=dtype)
        if coded == "dense":
            for n_, c in cl.items():
                sd[n_] = c.dense(device, dtype)
        elif coded == "packed":
            sd.update(cl)
        return sd

    def iter_state_dict(self, device="cpu", dtype=torch.float32):
        """Yield (name, tensor) for the whole model with original names (layer by layer, low memory)."""
        yield from self.top_state_dict(device, dtype).items()
        for l in range(self.n_layers):
            yield from self.layer_state_dict(l, device, dtype).items()

    @property
    def needs_external(self) -> bool:
        return bool(self.meta.get("external_source"))


def export_hf(run_or_dir, out: str | os.PathLike, dtype: str = "bfloat16", shard_gb: float = 4.0, em=None) -> Path:
    """Write the packed model as a plain Hugging Face checkpoint (dequantised, original tensor names)."""
    from safetensors.torch import save_file

    pm = PackedModel(run_or_dir)
    td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shard, size, idx, n_shard, total = {}, 0, {}, 0, 0
    names_per_shard: list[list[str]] = []

    def flush():
        nonlocal shard, size, n_shard
        if not shard:
            return
        n_shard += 1
        fn = f"model-{n_shard:05d}.safetensors"
        save_file({k: v.contiguous() for k, v in shard.items()}, str(out / fn), metadata={"format": "pt"})
        names_per_shard.append(list(shard))
        for k in shard:
            idx[k] = fn
        shard, size = {}, 0

    def add(name, t):
        nonlocal size, total
        t = t.to(td) if t.is_floating_point() else t
        shard[name] = t.cpu()
        b = t.numel() * t.element_size()
        size += b
        total += b
        if size >= shard_gb * 1e9:
            flush()

    for name, t in pm.top_state_dict(dtype=torch.float32).items():
        add(name, t)
    for l in range(pm.n_layers):
        for name, t in pm.layer_state_dict(l, dtype=torch.float32).items():
            add(name, t)
        if em is not None:
            em.emit("progress", stage="export", layer=l, total=pm.n_layers)
    flush()
    if n_shard == 1:  # single file: standard name, no index
        (out / "model-00001.safetensors").rename(out / "model.safetensors")
    else:
        (out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": idx}, indent=1))
    for fn in TOKENIZER_FILES:
        if (pm.dir / fn).exists():
            shutil.copy(pm.dir / fn, out / fn)
    cfg = json.loads((out / "config.json").read_text())
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = dtype
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "SNUG_EXPORT.json").write_text(json.dumps(dict(source=str(pm.dir), dtype=dtype,
                                                          note="dequantised from a Snug LittleBit-NL pack"), indent=1))
    return out
