"""``snug kapitsa``: what it takes to run a model's LittleBit-NL pack on Kapitsa, the fast C++ / Metal engine for Macs.

Works for any model: a pack (its real shapes and rates), or an original checkpoint (the shapes Snug would code).
It only reads configs and headers. What the port covers is in ``kapitsa/ported.json``, the how-to in ``kapitsa/README.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import hadamard as had
from . import host
from . import machine as mac
from .unpack import model_dir

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "runs" / "kapitsa-src"

# model_type -> the Kapitsa class that runs it (official Kapitsa, commit 528f2a0d; docs/models.md there)
FAMILIES = {
    **dict.fromkeys(("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"), ("Qwen35", "src/model/qwen35.cpp")),
    **dict.fromkeys(("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"), ("Qwen4Exp", "src/model/qwen4_exp.cpp")),
    "nemotron_h": ("NemotronH", "src/model/nemotron_h.cpp"), "dory": ("Dory", "src/model/dory.cpp"),
    "flint": ("Flint", "src/model/flint.cpp"), "clover_moe": ("Clover", "src/model/clover.cpp"),
    "hy_v4_flash": ("Hy4Flash", "src/model/hy4_flash.cpp"), "inkling2_loop": ("Inkling2", "src/model/inkling2.cpp"),
}


def ported(model_type: str) -> dict | None:
    """The entry of kapitsa/ported.json for this model_type."""
    f = REPO / "kapitsa" / "ported.json"
    models = json.loads(f.read_text())["models"] if f.exists() else []
    return next((m for m in models if model_type in m["model_types"]), None)


def gpu_budget_gb(ram_gb: float, here: bool) -> tuple[float, str]:
    """Kapitsa's default GPU budget (weights + chat memory + buffers), GB = 1e9 bytes: this Mac's own, or an estimate.
    ram_gb as Macs are sold (16, 64)."""
    limit, how = None, "estimate"
    if here and host.has_mlx():
        try:
            import mlx.core as mx

            info = getattr(mx, "device_info", None) or mx.metal.device_info
            limit, how = info()["max_recommended_working_set_size"] / 1e9, "this Mac"
        except (ImportError, AttributeError, KeyError):
            pass
    if limit is None:       # macOS's share of the RAM: 74% seen on a 16 GB M1 Pro, 81% on a 64 GB M1 Max
        limit = ram_gb * 1.0737 * (0.74 if ram_gb < 48 else 0.80)
    return round(limit - max(0.537, limit / 25), 1), how


def _config(path: Path) -> dict:
    raw = json.loads((path / "config.json").read_text())
    return {**raw, **raw["text_config"]} if isinstance(raw.get("text_config"), dict) else raw


def _from_pack(md: Path) -> dict:
    meta = json.loads((md / "littlebit_nl.json").read_text())
    shapes, ranks, rates, coded, moe, experts, ssd = {}, set(), set(), set(), False, 0, bool(meta["files"].get("ssd"))
    for layer in meta["layers"]:
        moe |= bool(layer["moe"])
        experts = max(experts, layer.get("num_experts") or 0)
        kind = "expert" if layer["moe"] else "dense MLP"
        for name, q in layer["proj"].items():
            shapes[(kind, "down" if name == "down" else "gate / up", q["m"], q["n"])] = True
            ranks.add(q.get("rank") or 0)
            rates.update(k for k in (q["k"] if isinstance(q["k"], list) else [q["k"]]) if k)
        coded.update(layer.get("mixer") or {})
    if meta["arch"].startswith("qwen4_exp") and experts == 513:
        experts = 512       # (the shared expert is stored as the last one)
    src = Path(meta.get("source_model") or "")
    cfg = _config(src) if (src / "config.json").is_file() else {}
    hidden = cfg.get("hidden_size") or next((m for kind, w, m, n in shapes if w == "down"), 0)
    size = sum(f.stat().st_size for f in md.glob("*.safetensors")) / 1e9
    return dict(model_type=meta["arch"], source="pack", hidden=hidden, checkpoint=src if cfg else None,
                top_k=cfg.get("num_experts_per_tok") or 0, shapes=list(shapes), rank=max(ranks or {0}),
                rates=sorted(rates), coded_mixers=sorted(coded), moe=moe, experts=experts, ssd=ssd, pack_gb=round(size, 1))


def _from_checkpoint(path: Path) -> dict:
    cfg = _config(path)
    first = lambda *ks: next((cfg[k] for k in ks if isinstance(cfg.get(k), int) and cfg[k] > 0), 0)  # noqa: E731
    d, dense, width = first("hidden_size"), first("intermediate_size"), first("moe_intermediate_size")
    experts = first("num_experts", "n_routed_experts", "num_local_experts")
    shapes = []
    if experts:
        w = width or dense
        shapes += [("expert", "gate / up", w, d), ("expert", "down", d, w)]
    elif dense:
        shapes += [("dense MLP", "gate / up", dense, d), ("dense MLP", "down", d, dense)]
    return dict(model_type=cfg.get("model_type", "?"), source="checkpoint", hidden=d, checkpoint=path,
                top_k=cfg.get("num_experts_per_tok") or 0, shapes=shapes, rank=0, rates=[],
                coded_mixers=[], moe=bool(experts), experts=experts, ssd=False, pack_gb=None)


def _load(path) -> dict:
    p = Path(path).expanduser()
    if (p / "config.json").is_file() and not (p / "littlebit_nl.json").exists():
        return _from_checkpoint(p)
    try:
        return _from_pack(model_dir(p if p.exists() else path))
    except (FileNotFoundError, SystemExit):
        raise SystemExit(f"{path}: neither a Snug run nor a model folder with a config.json") from None


def _sizes(p: Path, hw, budget: float) -> tuple[list[dict], float | None]:
    """RAM at a few rates and the fastest this GPU could write; ([], None) for an architecture Snug doesn't know."""
    from . import plan
    from .arch import get_arch
    from .ckpt import Checkpoint

    try:
        ck = Checkpoint(str(p))
        arch = get_arch(ck.config)
    except (NotImplementedError, KeyError, FileNotFoundError, SystemExit):
        return [], None
    rows = []
    for bits in (2.0, 2.25, 2.5, 3.0, 3.5, 4.0):
        r = plan.plan_model(arch, ck, plan.get_variant("A", bits=bits, embed_bits=4, head_bits=6), ctx=8192, hw=hw)
        rows.append(dict(bits=bits, ram_gb=r["ram_gb"], fits=r["ram_gb"] <= budget))
    pc = arch.param_counts()
    mix = arch.coded_mixer_params()
    act = (pc["experts_active"] if arch.n_experts else pc["dense_mlp"]) + mix
    other = pc["attn"] - mix + (pc["embed"] if arch.tie_embeddings else pc["lm_head"])
    return rows, round(1 / (act / (hw.trellis_gwps * 1e9) + other / (hw.q8_gwps * 1e9)), 1)


def check(path, machine: str | None = None, ram_gb: float | None = None) -> dict:
    m = _load(path)
    if machine and ram_gb is None:
        raise SystemExit("--machine needs --ram-gb (its memory, e.g. 16)")
    hw = mac.profile(machine, ram_gb)
    ram = ram_gb or round(hw.ram_gb * 1e9 / 2**30)      # (detected RAM is in units of 1e9 bytes)
    budget, how = gpu_budget_gb(ram, here=machine is None and ram_gb is None)
    mt = m["model_type"]
    rows, work = [], []

    def row(item, ok, detail, todo=None, size=None):
        rows.append(dict(item=item, ok=ok, detail=detail))
        if todo:
            work.append(dict(size=size, what=todo))

    fam = FAMILIES.get(mt)
    port = ported(mt)
    row("Kapitsa runs this architecture", bool(fam), f"class {fam[0]} ({fam[1]})" if fam else f"no class for {mt!r}",
        None if fam else f"write a Kapitsa model class for {mt}: loader, attention, MLP, KV cache, prefill and decode (copy "
        "the closest of src/model/qwen35.cpp, nemotron_h.cpp); get it right with affine weights before any trellis", "large")
    need = sorted({n for _, _, a, b in m["shapes"] for n in (a, b)})
    bad = [n for n in need if not had.supported(n)]
    orders = {n: had.factor(n) for n in need if n not in bad}
    same = bool(port) and bool(m["shapes"]) and port["kind"] == ("expert" if m["moe"] else "dense") \
        and all({a, b} == {port["hidden"], port["width"]} for _, _, a, b in m["shapes"]) \
        and m["experts"] <= port.get("max_experts", 0) and m["top_k"] <= port.get("max_top_k", 0)
    kinds = sorted({s[0] for s in m["shapes"]})
    text = "; ".join(f"{k} {w} [{o}, {i}]" for k, w, o, i in m["shapes"]) or "no MLP shapes found in the config"
    if bad:
        row("Hadamard sizes", False, f"{bad} have no Hadamard matrix Snug builds", "Snug cannot code these sizes: pad them in "
            "an arch plugin first", "large")
    elif orders:
        m0 = sorted({o[0] for o in orders.values()})
        new = [x for x in m0 if x != 20]
        row("Hadamard stage", same, ", ".join(f"{n} = {'H%d x ' % a if a > 1 else ''}2^{b}" for n, (a, b) in orders.items()),
            None if same else "Hadamard stages for " + ", ".join(
                "plain powers of two (the H20 stage left out)" if x == 1 else f"H{x} (Paley)" for x in new or m0) +
            " and these lengths in lbnl_in_*, lbnl_mid_* and lbnl_fin (src/kernels/lbnlmoe.metal), and in hadamard() of "
            "src/model/moe_lbnl.cpp, the CPU reference", "small" if new in ([], [1]) else "medium")
    row("trellis kernels", same, text, None if same else (
        "expert kernels for this shape: the sizes are fixed in lbnlmoe.metal, moe_lbnl.cpp (shapes_ok) and the 512-expert "
        "top-k" if "expert" in kinds else "dense matvec, verify and prefill kernels from the expert ones: no routing, but "
        "long rows, so split a row's inputs over simdgroups"), "medium" if "expert" in kinds else "large")
    row("loader + model wiring", same, "reads Snug's layer files" if same else "reads Snug's experts for Flash-Next only",
        None if same else (f"load Snug's tensors in {fam[1] if fam else 'the new class'} (as lbnl_lin does) and call the new "
                           "kernels in decode, verify and prefill"), "medium")
    row("pack converter", same, "tools/littlebit_pack.py" if same else "tools/littlebit_pack.py takes Flash-Next only",
        None if same else "a converter for this model: link Snug's layer files, write the rest as MLX affine under the names "
        "Kapitsa's class reads, and put expert_quant {format: littlebit-nl} in config.json", "small")
    if m["source"] == "pack":
        if m["rank"]:
            row("low-rank base", False, f"rank {m['rank']}", "add the base term sU sV u1 mid v2, or pack with base 0", "medium")
        if m["ssd"]:
            row("experts on the SSD", False, "variant B / C pack", "use a variant A pack: the port keeps every expert in RAM",
                "blocked")
        if m["coded_mixers"]:
            row("trellis-coded mixers", True, f"{', '.join(m['coded_mixers'])}: rewritten as affine from the original "
                "checkpoint (bigger; check the fit)")
    sizes, ceiling = _sizes(m["checkpoint"], hw, budget) if m["checkpoint"] else ([], None)
    if m["source"] == "pack":
        sizes = []
    elif not sizes:
        row("Snug can compress it", False, f"no architecture plugin for {mt!r}",
            f"`snug agent build --model {path} --target arch`: without a pack there is nothing to run", "medium")
        work.insert(0, work.pop())
    best = max((s["bits"] for s in sizes if s["fits"]), default=None)
    fits = m["pack_gb"] + 0.5 <= budget if m["pack_gb"] else (best is not None if sizes else None)
    if fits is False:
        verdict = f"does not fit {ram:.0f} GB of memory: no kernel work helps. Pick a smaller model or a bigger Mac"
    elif all(r["ok"] for r in rows):
        verdict = "supported: build with kapitsa/build.sh and convert the pack (kapitsa/README.md)"
        if hw.name not in port["checked_on"]:
            verdict += f"; only checked on {', '.join(port['checked_on'])}, so tune it for {hw.name} first"
        if port.get("note"):
            verdict += f". Note: {port['note']}"
    elif not fam:
        verdict = "new architecture for Kapitsa: the largest job. Use Snug's own mlx / torch runtime unless speed is worth it"
    else:
        verdict = "Kapitsa knows the architecture; it needs the trellis work below"
    return dict(model=str(path), model_type=mt, source=m["source"], hidden=m["hidden"], experts=m["experts"], rows=rows, work=work,
                machine=hw.name, ram_gb=round(ram), checked_on=(port or {}).get("checked_on", []), budget_gb=budget, budget_from=how, pack_gb=m["pack_gb"], sizes=sizes,
                max_bits=best, fits=fits, ceiling_tok_s=ceiling, kapitsa_source=str(SRC) if SRC.exists() else None,
                verdict=verdict)


def print_check(c: dict) -> None:
    print(f"\n  {c['model']}  (model_type {c['model_type']}, from the {c['source']})")
    for r in c["rows"]:
        print(f"   {'ok ' if r['ok'] else ' - '} {r['item']:<32} {r['detail']}")
    print(f"\n  {c['machine']}, {c['ram_gb']} GB: about {c['budget_gb']} GB for weights, chat memory and buffers ({c['budget_from']})")
    if c["pack_gb"]:
        print(f"    this pack: {c['pack_gb']} GB, {'fits' if c['fits'] else 'does NOT fit'}")
    for s in c["sizes"]:
        print(f"    {s['bits']:>4} bits: {s['ram_gb']:>6.1f} GB  {'fits' if s['fits'] else 'does not fit'}")
    if c["ceiling_tok_s"]:
        print(f"    speed limit of this GPU: ~{c['ceiling_tok_s']:.0f} tok/s without a drafter (estimate; real speed is lower)")
    if c["work"]:
        print("\n  to build, in this order:")
        for i, w in enumerate(c["work"], 1):
            print(f"    {i}. [{w['size']}] {w['what']}")
    print(f"\n  -> {c['verdict']}\n")
