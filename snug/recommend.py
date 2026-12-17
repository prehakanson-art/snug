"""``snug recommend``: the "give me the compressions for this model" step.

Runs the size / RAM / speed planner across a sweep of average bit-widths for *this* Mac, maps each
bit-width to an approximate quality tier, prints a comparison table, and picks a recommended
compression size. No GPU and no weights are loaded here -- it reads the model config only, so it is
fast. The real tokens/s and the real KLD come later from ``snug bench`` / ``snug eval`` on the
finished build; everything here is clearly labelled an estimate.

Quality mapping: the trellis code is QTIP-class, roughly a GGUF k-quant at ~0.8 fewer bits/weight
(measured rule of thumb). The KLD-vs-BF16 figures are anchored to Unsloth's published
top-1 / mean-KLD numbers for the k-quants, extrapolated by the 0.8-bit offset.
"""
from __future__ import annotations

from dataclasses import dataclass

from .arch import get_arch
from .ckpt import Checkpoint
from .machine import profile
from .plan import get_variant, inspect_model, plan_model

DEFAULT_BITS = [2.25, 2.5, 3.0, 3.5, 4.0, 4.25]


@dataclass
class Quality:
    equiv: str       # approximate GGUF k-quant equivalent
    tier: str        # short verdict
    kld: float       # approx mean KLD vs BF16 (lower is better; <0.035 ~ indistinguishable)


def quality_for(avg_bits: float) -> Quality:
    """Map average coded bits/weight to an approximate quality tier (estimate)."""
    eff = avg_bits + 0.8   # QTIP-class code ~ a k-quant with this many bits/weight
    # (upper bound on avg_bits, equivalent k-quant, verdict, approx mean KLD vs BF16)
    table = [
        (2.15, "~Q2_K",        "lossy",                    0.225),
        (2.40, "~Q3_K (low)",  "noticeable loss",          0.150),
        (2.75, "~Q3_K",        "noticeable loss",          0.107),
        (3.25, "~IQ4_XS",      "small loss",               0.084),
        (3.75, "~Q4_K_XL",     "near-lossless",            0.047),
        (4.15, "~Q4_K_XL+",    "near-lossless",            0.038),
        (4.40, "~Q5_K",        "closest to lossless",      0.030),
        (99.0, "~Q6_K",        "effectively lossless",     0.027),
    ]
    for hi, equiv, tier, kld in table:
        if avg_bits <= hi:
            return Quality(equiv, tier, kld)
    return Quality("~Q6_K", "effectively lossless", 0.027)


def _fits(ram_gb: float, target: float, headroom_margin: float = 0.0) -> str:
    if ram_gb <= target - headroom_margin:
        return "yes"
    if ram_gb <= target:
        return "tight"
    return "NO"


def recommend(a, em) -> None:
    from . import hardware
    from .estimate import estimate

    ck = Checkpoint(a.model)
    arch = get_arch(ck.config)
    hwp = hardware.resolve(getattr(a, "machine", None), getattr(a, "ram_gb", None))
    apple = hwp.vendor == "apple"
    # Macs keep the calibrated MLX model (plan.py); other machines use estimate.py with a chosen runtime
    rt = getattr(a, "runtime", None) or ("mlx" if apple else "fused")
    hw = profile(hwp.key, ram_gb=hwp.mem_gb) if apple else None
    info = inspect_model(arch, ck)
    moe = arch.n_experts > 0

    if a.target_ram_gb is not None:
        target_ram = a.target_ram_gb
    elif hwp.memory == "vram":
        target_ram = max(1.0, hwp.mem_gb - 0.6)          # the model lives in GPU memory
    else:
        target_ram = max(2.0, hwp.mem_gb - a.headroom_gb)

    def speed(p, bits):
        if apple and rt == "mlx":
            return p["est_tok_s"]
        e = estimate(arch, ck, bits, hwp, rt, embed_bits=a.embed_bits, head_bits=a.head_bits,
                     headroom_gb=a.headroom_gb)
        return [round(e.tok_s[0], 2), round(e.tok_s[2], 2)]

    bits_list = ([float(x) for x in a.bits.split(",")] if a.bits else list(DEFAULT_BITS))
    bits_list = sorted({round(b, 3) for b in bits_list})

    rows = []
    for b in bits_list:
        try:
            v = get_variant("A", a.other_bits, 0.0, bits=b, embed_bits=a.embed_bits, head_bits=a.head_bits)
        except ValueError:
            continue
        p = plan_model(arch, ck, v, target_ram_gb=None, hw=hw)
        q = quality_for(p["avg_bits_experts"])
        lo, hi = speed(p, b)
        rows.append(dict(variant="A", bits=b, avg_bits=p["avg_bits_experts"], disk_gb=p["disk_gb"],
                         ram_gb=p["ram_gb"], ssd_gb=p.get("ssd_tier_gb", 0.0), ts_lo=lo, ts_hi=hi,
                         fits=_fits(p["ram_gb"], target_ram), equiv=q.equiv, tier=q.tier, kld=q.kld))

    # MoE with an SSD tier: if nothing fits all-in-RAM, show B / C shifted to the RAM budget
    tier_rows = []
    if moe and all(r["fits"] == "NO" for r in rows):
        for name in ("B", "C"):
            v = get_variant(name, a.other_bits, 0.0, embed_bits=a.embed_bits, head_bits=a.head_bits)
            p = plan_model(arch, ck, v, target_ram_gb=target_ram, hw=hw)
            q = quality_for(p["avg_bits_experts"])
            lo, hi = p["est_tok_s"] if apple else speed(p, p["avg_bits_experts"])
            tier_rows.append(dict(variant=name, bits=p["avg_bits_experts"], avg_bits=p["avg_bits_experts"],
                                  disk_gb=p["disk_gb"], ram_gb=p["ram_gb"], ssd_gb=p.get("ssd_tier_gb", 0.0),
                                  ts_lo=lo, ts_hi=hi, fits=_fits(p["ram_gb"], target_ram),
                                  equiv=q.equiv, tier=q.tier, kld=q.kld))

    # recommendation: highest quality that fits the RAM budget and meets the speed floor
    candidates = [r for r in rows if r["fits"] in ("yes", "tight") and r["ts_hi"] >= a.min_tok_s]
    rec = None
    rec_reason = ""
    if candidates:
        rec = max(candidates, key=lambda r: r["avg_bits"])
        why = ("decode is compute-bound on this GPU" if apple else
               "decode reads fewer bytes at lower bits, so check the tok/s column")
        rec_reason = (f"largest size that fits ~{target_ram:.1f} GB with headroom and stays above "
                      f"{a.min_tok_s:.0f} tok/s; higher bits = better quality ({why})")
    elif tier_rows:
        fit_tier = [r for r in tier_rows if r["fits"] in ("yes", "tight")]
        if fit_tier:
            rec = min(fit_tier, key=lambda r: r["avg_bits"])  # smallest that fits with the SSD tier
            rec_reason = ("model is too large to hold entirely in RAM at any rate; this variant keeps the "
                          "hot experts in RAM and streams the coldest from SSD")
    elif rows:
        rec = min(rows, key=lambda r: r["ram_gb"])
        rec_reason = (f"nothing fits ~{target_ram:.1f} GB; this is the smallest option -- it will use swap "
                      "and run slowly, or needs a Mac with more RAM")

    payload = dict(
        model=info["model"], arch=info["arch"], params_total=info["params_total"],
        params_active=info["params_active"], num_layers=info["num_layers"], num_experts=info["num_experts"],
        disk_gb_bf16=info["disk_gb"], machine=(hw.as_dict() if hw else dict(
            name=hwp.key, ram_gb=hwp.mem_gb, gpu_cores=0, bw_gbps=hwp.bw_gbps, detected=hwp.detected,
            label=hwp.name, memory=hwp.memory)), runtime=rt, target_ram_gb=round(target_ram, 1),
        min_tok_s=a.min_tok_s, rows=rows, tier_rows=tier_rows,
        recommended=rec, recommended_reason=rec_reason,
    )
    em.emit("recommendation", **payload)

    if not em.json_mode:
        _print_table(payload, moe)


def _print_table(p: dict, moe: bool) -> None:
    import sys

    w = sys.stdout.write
    hw = p["machine"]
    bf16 = p["disk_gb_bf16"]
    name = p["model"].rstrip("/").split("/")[-1]
    w("\n")
    w(f"  Model:   {name}  ({p['arch']})\n")
    tot = p["params_total"] / 1e9
    act = p["params_active"] / 1e9
    if moe:
        w(f"           {tot:.1f}B params ({act:.1f}B active/token), {p['num_experts']} experts, "
          f"{p['num_layers']} layers\n")
    else:
        w(f"           {tot:.1f}B params, {p['num_layers']} layers (dense)\n")
    w(f"           original (BF16) on disk: {bf16:.1f} GB\n")
    tag = "detected" if hw["detected"] else "assumed"
    if hw.get("label"):
        mem = "VRAM" if hw.get("memory") == "vram" else "RAM"
        w(f"  Machine: {hw['label']} ({tag})  -  {hw['ram_gb']:.0f} GB {mem}, ~{hw['bw_gbps']:.0f} GB/s\n")
        w(f"  Runtime: {p['runtime']}" + ("  (fused kernel to build: `snug agent build --target fused`; "
                                         "`snug estimate` shows today's torch runtimes)" if p["runtime"] == "fused"
                                         else "") + "\n")
        w(f"  Budget:  keep the model under ~{p['target_ram_gb']:.1f} GB of {mem}\n\n")
    else:
        w(f"  Machine: {hw['name']} ({tag})  -  {hw['ram_gb']:.0f} GB RAM, {hw['gpu_cores']}-core GPU, "
          f"~{hw['bw_gbps']:.0f} GB/s\n")
        w(f"  Budget:  keep the model under ~{p['target_ram_gb']:.1f} GB of RAM "
          f"(leaving the rest for macOS)\n\n")

    hdr = f"  {'bits':>5}  {'disk GB':>8}  {'RAM GB':>7}  {'fits':>5}  {'est tok/s':>11}  {'quality (estimate)':<34}\n"
    w(hdr)
    w("  " + "-" * (len(hdr) - 3) + "\n")

    def line(r, is_tier=False):
        bits = f"{r['bits']:.2f}" if not is_tier else f"{r['variant']}:{r['avg_bits']:.2f}"
        ts = f"{r['ts_lo']:.1f}-{r['ts_hi']:.1f}"
        qual = f"{r['equiv']:<11} {r['tier']}"
        star = " *" if (p["recommended"] and r is p["recommended"]) else ""
        w(f"  {bits:>5}  {r['disk_gb']:>8.1f}  {r['ram_gb']:>7.1f}  {r['fits']:>5}  {ts:>11}  {qual:<32}{star}\n")

    for r in p["rows"]:
        line(r)
    if p["tier_rows"]:
        w("\n  with an SSD tier (hot experts in RAM, coldest streamed from SSD):\n")
        for r in p["tier_rows"]:
            line(r, is_tier=True)

    w("\n")
    rec = p["recommended"]
    if rec:
        label = f"{rec['bits']:.2f} bits" if rec.get("variant") == "A" else f"variant {rec['variant']}"
        w(f"  -> Recommended: {label}  "
          f"({rec['disk_gb']:.1f} GB on disk, ~{rec['ram_gb']:.1f} GB RAM, "
          f"~{rec['ts_lo']:.1f}-{rec['ts_hi']:.1f} tok/s, {rec['equiv']} {rec['tier']})\n")
        w(f"     {p['recommended_reason']}\n")
    else:
        w("  -> No suitable size found.\n")
    w("\n  tok/s is an estimate for this machine; quality is extrapolated from QTIP/k-quant results.\n")
    w("  The real speed and the real quality come from `snug bench` and `snug eval` on the finished build.\n\n")
    sys.stdout.flush()
