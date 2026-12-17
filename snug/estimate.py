"""Tokens/s estimator ("t/s guesser") for any model x bit-width x machine x runtime.

Decode of one token has to (a) move the bytes of every weight it touches, (b) run the arithmetic that turns those
bytes into numbers, and (c) pay a fixed launch/dispatch cost per layer. Which one dominates depends on the runtime:

* ``mlx``          Apple Silicon, Snug's Metal kernels. Uses plan.py's model (calibrated on a real M1 Max), so the
                   numbers match ``snug recommend`` exactly. Trellis decode is compute-bound here.
* ``fused``        What a fused trellis matvec kernel reaches on this hardware (the thing ``snug agent build`` writes
                   for CUDA / ROCm / CPU). Same physics as mlx: max(decode compute, packed bytes / bandwidth).
* ``torch``        The portable packed runtime that exists today: each coded linear is decoded into a temporary
                   weight every forward, so int64 temporaries (~190 B/weight at 3 bits) dominate. Slow, low memory.
* ``torch-dense``  Weights decoded once to bf16/fp16: 2 bytes/weight read per token (memory-bound), more memory.

Every figure is an estimate with a range. Once ``snug bench`` / ``snug verify`` has measured a runtime on a
machine, its measured/estimated ratio is applied automatically (calibration.py) and the output says so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import calibration
from . import hardware as hwmod
from . import machine as mac
from . import trellis as tr
from .plan import affine_bits, embed_head_bits, get_variant, plan_model

# arithmetic per decoded weight of the trellis matvec (from the M1 Max: 10.4 TFLOPS fp32 -> 491 Gweights/s)
OPS_PER_WEIGHT = 10.4e12 / 491e9
# how well each vendor's kernels reach peak, relative to the hand-tuned Metal kernels
VENDOR_KERNEL_EFF = {"apple": 1.0, "nvidia": 0.8, "amd": 0.6, "intel": 0.5, "cpu": 0.5}
# realised / theoretical memory bandwidth
BW_EFF = {"apple": mac._BW_EFFICIENCY, "nvidia": 0.80, "amd": 0.70, "intel": 0.60, "cpu": 0.60}
# fixed per-layer per-token cost, seconds (eager transformers vs fused kernels)
LAYER_OVERHEAD = {"torch": {"nvidia": 120e-6, "amd": 160e-6, "intel": 200e-6, "apple": 250e-6, "cpu": 150e-6},
                  "fused": {"nvidia": 25e-6, "amd": 35e-6, "intel": 40e-6, "apple": 15e-6, "cpu": 30e-6}}
PCIE_GBPS = 25.0
MTP_ACCEPT = 0.7       # typical MTP draft acceptance on chat text

RUNTIMES = ("mlx", "fused", "torch", "torch-dense")


@dataclass
class Est:
    runtime: str
    tok_s: tuple            # (lo, mid, hi)
    bound: str              # what limits decode
    mem_gb: float           # memory the runtime needs
    fits: str               # yes / tight / NO
    prompt_tok_s: float = 0.0
    spec: dict = field(default_factory=dict)   # {1: mid tok/s with --spec 1, 2: ...}
    calibrated: int = 0     # number of measurements the correction is based on
    notes: list = field(default_factory=list)
    exists: bool = True     # False: hypothetical (no runtime built yet)

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["tok_s"] = [round(x, 2) for x in self.tok_s]
        d["prompt_tok_s"] = round(self.prompt_tok_s, 1)
        d["spec"] = {str(k): round(v, 2) for k, v in self.spec.items()}
        return d


def _workload(arch, bits: float, other_bits: int = 8, embed_bits=None, head_bits=None, ctx: int = 4096,
              code_mixer: bool = True) -> dict:
    pc = arch.param_counts()
    moe = arch.n_experts > 0
    mix = arch.coded_mixer_params() if code_mixer else 0
    coded = (pc["experts_active"] + (pc["dense_mlp"] if moe else 0) if moe else pc["dense_mlp"]) + mix
    other = pc["attn"] - mix
    eb, hb = embed_head_bits(other_bits, embed_bits, head_bits, arch.tie_embeddings)
    head = pc["lm_head"] if not arch.tie_embeddings else pc["embed"]
    kv = 2 * arch.n_kv_layers * arch.n_kv * arch.head_dim * ctx * 2 + arch.state_bytes
    return dict(
        moe=moe, layers=arch.n_layers, coded=coded, other=other, head=head, total=pc["total"],
        active=pc["active"], kv=kv,
        packed_bytes=coded * bits / 8 + other * affine_bits(other_bits) / 8 + head * affine_bits(hb) / 8,
        dense_bytes=(coded + other + head) * 2,
    )


def _spec(mid: float, compute_frac: float) -> dict:
    out = {}
    for n in (1, 2):
        toks = (1 - MTP_ACCEPT ** (n + 1)) / (1 - MTP_ACCEPT)
        cost = 1 + n * (0.1 + 0.5 * compute_frac)     # verifying n extra tokens: ~free if memory-bound
        out[n] = mid * toks / cost
    return out


def _fits(need: float, budget: float) -> str:
    return "yes" if need <= budget * 0.9 else ("tight" if need <= budget else "NO")


def _budget(hw, headroom_gb: float) -> float:
    if hw.memory == "vram":
        return hw.mem_gb - 0.6
    return max(1.0, hw.mem_gb - headroom_gb)


def estimate(arch, ck, bits: float, hw: hwmod.HW, runtime: str, ctx: int = 4096, other_bits: int = 8,
             embed_bits=None, head_bits=None, headroom_gb: float = 5.0, device: str | None = None) -> Est:
    w = _workload(arch, bits, other_bits, embed_bits, head_bits, ctx)
    v = hw.vendor
    budget = _budget(hw, headroom_gb)
    variant = get_variant("A", other_bits, 0.0, bits=bits, embed_bits=embed_bits, head_bits=head_bits)
    packed_ram = plan_model(arch, ck, variant, None, ctx=ctx)["ram_gb"]
    notes: list[str] = []
    bw = hw.bw_gbps * BW_EFF[v] * 1e9

    if runtime == "mlx":
        if v != "apple":
            return Est("mlx", (0, 0, 0), "n/a", packed_ram, "NO", notes=["MLX runs on Apple Silicon only"],
                       exists=False)
        bw_t, std_cores, gen = mac.CHIPS[hw.key]
        m = mac._from_spec(hw.key, bw_t, hw.gpu_cores or std_cores, gen, hw.mem_gb, hw.detected)
        p = plan_model(arch, ck, variant, None, ctx=ctx, hw=m)
        lo, hi = p["est_tok_s"]
        mid = math.sqrt(lo * hi)
        t_c = w["coded"] / (m.trellis_gwps * 1e9)
        t_m = w["packed_bytes"] / (m.bw_gbps * 1e9)
        e = Est("mlx", (lo, mid, hi), "trellis compute" if t_c > t_m else "memory bandwidth", p["ram_gb"],
                _fits(p["ram_gb"], budget), notes=notes)
        e.prompt_tok_s = hw.fp16_tflops * 1e12 * 0.35 / (2 * w["active"])
        e.spec = _spec(mid, t_c / (t_c + t_m))
        return _calibrate(e, hw, w["moe"])

    if runtime == "fused":
        gw = hw.fp32_tflops * 1e12 / OPS_PER_WEIGHT * VENDOR_KERNEL_EFF[v]
        t_c = w["coded"] / gw
        t_m = (w["packed_bytes"] + w["kv"]) / bw
        t = max(t_c, t_m) + 0.25 * min(t_c, t_m) + w["layers"] * LAYER_OVERHEAD["fused"][v]
        mid = 1 / t
        e = Est("fused", (mid * 0.6, mid, mid * 1.15), "trellis compute" if t_c > t_m else "memory bandwidth",
                packed_ram, _fits(packed_ram, budget), exists=False,
                notes=["needs a fused trellis kernel for this hardware: `snug agent build --target fused`"])
        e.prompt_tok_s = hw.fp16_tflops * 1e12 * 0.3 / (2 * w["active"])
        e.spec = _spec(mid, t_c / (t_c + t_m))
        return _calibrate(e, hw, w["moe"])

    if runtime == "torch":
        k = max(2, round(bits))
        win = math.ceil(tr.DEFAULT_L / (k * tr.vdim(k)))
        dec_bytes = 8 * (2 * k + 2 * win + 6) + 4          # int64 temporaries + fp16 write/read of W'
        dec_bw = bw
        if device == "mps" or (v == "apple" and device in (None, "mps")):
            # the int decode runs on the CPU cores on Apple; measured ~20 GB/s of int64 temporaries on an M1 Max
            # (Qwen3-0.6B pack: 0.38 tok/s), scaled by memory bandwidth for other chips
            dec_bw = 20e9 * hw.bw_gbps / 400
            notes.append("on Apple the torch runtime decodes trellis codes on the CPU (MPS lacks fast int64 ops)")
        elif v == "cpu":
            dec_bw = bw * 0.35                              # roll/gather passes run well below streaming bandwidth
        t_dec = w["coded"] * dec_bytes / dec_bw
        t_rest = ((w["other"] + w["head"]) * 2 + w["kv"]) / bw
        t = t_dec + t_rest + w["layers"] * LAYER_OVERHEAD["torch"][v]
        mid = 1 / t
        mem = packed_ram + 0.5 + 2 * 2 * max(1, w["coded"] / max(1, arch.n_layers) / 3) / 1e9
        e = Est("torch", (mid * 0.6, mid, mid * 1.3), "per-forward trellis decode traffic", mem,
                _fits(mem, budget), notes=notes)
        e.prompt_tok_s = mid * 64      # the decode cost is paid once per forward, not per prompt token
        e.spec = _spec(mid, 0.9)
        return _calibrate(e, hw, w["moe"])

    if runtime == "torch-dense":
        need = (w["total"] * 2 + w["kv"]) / 1e9 + 0.5
        t = (w["dense_bytes"] + w["kv"]) / bw + w["layers"] * LAYER_OVERHEAD["torch"][v]
        bound = "memory bandwidth"
        if hw.memory == "vram" and need > budget:
            spill = (need - budget) * 1e9 * (w["dense_bytes"] / max(1, w["total"] * 2))
            t += spill / (PCIE_GBPS * 1e9)
            bound = "PCIe offload (weights don't fit VRAM)"
            notes.append(f"~{need - budget:.1f} GB of bf16 weights would live in system RAM and cross PCIe every token")
        mid = 1 / t
        fits = _fits(need, budget) if hw.memory != "vram" else ("offload" if need > budget else _fits(need, budget))
        e = Est("torch-dense", (mid * 0.7, mid, mid * 1.15), bound, need, fits, notes=notes)
        e.prompt_tok_s = hw.fp16_tflops * 1e12 * 0.35 / (2 * w["active"])
        e.spec = _spec(mid, 0.1)
        return _calibrate(e, hw, w["moe"])

    raise ValueError(f"unknown runtime {runtime!r} (known: {', '.join(RUNTIMES)})")


def _calibrate(e: Est, hw, moe: bool) -> Est:
    f, n = calibration.factor(hw.key, e.runtime, moe)
    if n:
        lo, mid, hi = e.tok_s
        # with measurements the range tightens around the corrected mid-point
        e.tok_s = (mid * f * 0.85, mid * f, mid * f * 1.1)
        e.spec = {k: v * f for k, v in e.spec.items()}
        e.calibrated = n
        e.notes.append(f"corrected x{f:.2f} from {n} measured run(s) on this machine")
    return e


def default_runtimes(hw) -> list[str]:
    return ["mlx", "torch", "torch-dense"] if hw.vendor == "apple" else ["fused", "torch", "torch-dense"]


def run_cli(a, em) -> None:
    import json
    from pathlib import Path

    from .arch import get_arch
    from .ckpt import Checkpoint

    if a.run:
        from .unpack import model_dir

        md = model_dir(a.run)
        meta = json.loads((md / "littlebit_nl.json").read_text())
        src = Path(meta.get("source_model", ""))
        ck = Checkpoint(src if (src / "config.json").exists() else md)
        bits = a.bits or meta.get("avg_bits_experts") or 3.0
        c = meta.get("config", {})
        embed_bits, head_bits = c.get("embed_bits"), c.get("head_bits")
    else:
        ck = Checkpoint(a.model)
        bits = a.bits or 3.0
        embed_bits, head_bits = a.embed_bits, a.head_bits
    arch = get_arch(ck.config)
    def _m(spec: str):          # "m4:16" = an M4 with 16 GB; "rtx4090" = its stock VRAM
        name, _, mem = spec.partition(":")
        return hwmod.resolve(name.strip(), float(mem) if mem else None)

    machines = [_m(m) for m in a.compare.split(",")] if a.compare else [hwmod.resolve(a.machine, a.ram_gb)]
    rows = []
    for hw in machines:
        rts = default_runtimes(hw) if a.runtime in (None, "all") else a.runtime.split(",")
        for rt in rts:
            e = estimate(arch, ck, float(bits), hw, rt, ctx=a.ctx, embed_bits=embed_bits, head_bits=head_bits,
                         headroom_gb=a.headroom_gb)
            rows.append(dict(machine=hw.as_dict(), **e.as_dict()))
    pc = arch.param_counts()
    em.emit("estimate", model=str(ck.dir), arch=arch.model_type, params_total=pc["total"],
            params_active=pc["active"], bits=float(bits), ctx=a.ctx, rows=rows)
    if not em.json_mode:
        _print(ck, arch, float(bits), a.ctx, rows)


def _print(ck, arch, bits, ctx, rows) -> None:
    import sys

    w = sys.stdout.write
    pc = arch.param_counts()
    name = str(ck.dir).rstrip("/").split("/")[-1]
    moe = f", {pc['active'] / 1e9:.1f}B active" if arch.n_experts else ""
    w(f"\n  {name} ({arch.model_type}, {pc['total'] / 1e9:.1f}B{moe}) at {bits:.2f} bits, context {ctx}\n\n")
    w(f"  {'machine':<26} {'runtime':<12} {'decode tok/s':>15} {'+spec2':>7} {'prompt t/s':>10} "
      f"{'mem GB':>7} {'fits':>7}  limited by\n")
    w("  " + "-" * 112 + "\n")
    for r in rows:
        lo, mid, hi = r["tok_s"]
        if r["fits"] == "NO" and r["runtime"] == "mlx" and mid == 0:
            continue
        mname = r["machine"]["name"][:26]
        ts = f"{lo:.1f}-{hi:.1f}" if hi >= 1 else f"{lo:.2f}-{hi:.2f}"
        tag = "" if r["exists"] else " (to build)"
        cal = " [cal]" if r["calibrated"] else ""
        sp = r["spec"].get("2", 0)
        sps = f"{sp:.1f}" if sp >= 1 else f"{sp:.2f}"
        w(f"  {mname:<26} {r['runtime'] + tag:<12} {ts + cal:>15} {sps:>7} {r['prompt_tok_s']:>10.0f} "
          f"{r['mem_gb']:>7.1f} {r['fits']:>7}  {r['bound']}\n")
    notes = sorted({n for r in rows for n in r["notes"]})
    if notes:
        w("\n" + "".join(f"  - {n}\n" for n in notes))
    w("\n  Estimates (spec-sheet bandwidth/compute + measured Snug kernels). `snug bench` / `snug verify` record the\n"
      "  real speed and later estimates on the same machine are corrected from it ([cal]).\n\n")
    sys.stdout.flush()
