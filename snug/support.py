"""``snug support`` (what works for a model, here, today) and ``snug tiny`` (a small random copy to test on)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import hadamard as had
from . import host, runtimes
from .arch import all_archs


def _config(path: Path) -> dict:
    p = Path(path)
    if (p / "model" / "config.json").exists():
        p = p / "model"
    return json.loads((p / "config.json").read_text())


def transformers_class(cfg: dict) -> str | None:
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

        return MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(cfg.get("model_type"))
    except Exception:
        return None


def _dims(cfg: dict) -> dict:
    keys = ("hidden_size", "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size")
    return {k: cfg[k] for k in keys if isinstance(cfg.get(k), int) and cfg[k] > 0}


def support(path) -> dict:
    cfg = _config(path)
    mt = cfg.get("model_type", "?")
    archs = all_archs(refresh=True)
    rts = runtimes.all_runtimes(refresh=True)
    hf = transformers_class(cfg)
    dims = _dims(cfg)
    bad_dims = {k: v for k, v in dims.items() if not had.supported(v)}
    rows = []
    from .arch import ARCHS

    if mt in ARCHS:
        detail = "built in"
    elif mt in archs:
        detail = "plugin"
    else:
        detail = "missing: needs an Arch subclass (snug/plugins/archs)"
    rows.append(dict(item="compress (arch definition)", ok=mt in archs, detail=detail))
    rows.append(dict(item="Hadamard sizes", ok=not bad_dims,
                     detail="ok" if not bad_dims else f"unsupported orders {bad_dims} (needs m0*2^p, m0 Paley)"))
    rows.append(dict(item="transformers modelling code", ok=hf is not None,
                     detail=hf or ("custom code (auto_map)" if cfg.get("auto_map") else
                                   "none: torch runtime needs a plugin with its own forward")))
    for r in rts:
        ok_here, why = r.available()
        handles = r.handles(mt)
        if r.name in ("torch", "torch-dense"):
            handles = hf is not None
        rows.append(dict(item=f"runtime {r.name}", ok=handles and ok_here,
                         detail=(("handles this arch" if handles else "does not handle this arch") +
                                 ("" if ok_here else f"; not usable here: {why}"))))
    can_compress = mt in archs and not bad_dims
    can_run = any(r["ok"] for r in rows if r["item"].startswith("runtime "))
    nxt = []
    if not can_compress:
        nxt.append("snug agent build --model <dir> --target arch     # add compression support")
    if not can_run:
        nxt.append("snug agent build --model <dir> --target runtime  # build + verify a runtime")
    if can_compress and can_run:
        nxt.append("snug recommend --model <dir>  then  snug compress ...  then  snug verify --run runs/<id>")
    nxt.append("snug agent build --model <dir> --target fused     # optional: fast fused kernel for this GPU")
    return dict(model=str(path), model_type=mt, host=host.info().as_dict(), rows=rows, can_compress=can_compress,
                can_run=can_run, next=nxt)


def print_support(s: dict) -> None:
    print(f"\n  {s['model']}  (model_type {s['model_type']})")
    h = s["host"]
    gp = ", ".join(g["name"] for g in h["gpus"]) or "no GPU"
    print(f"  this machine: {h['os']} {h['arch']}, {h['ram_gb']} GB RAM, {gp}; best backend {h['best_backend']}\n")
    for r in s["rows"]:
        print(f"   {'ok ' if r['ok'] else ' - '} {r['item']:<32} {r['detail']}")
    print("\n  next:")
    for n in s["next"]:
        print(f"    {n}")
    print()


# ----------------------------------------------------------------------------- tiny copies

_SHRINK = {
    "hidden_size": 256, "intermediate_size": 512, "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
    "num_experts": 8, "n_routed_experts": 8, "num_local_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 64, "linear_value_head_dim": 64,
    "q_lora_rank": 64, "kv_lora_rank": 32, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 64,
    "first_k_dense_replace": 1, "n_group": 1, "topk_group": 1, "max_window_layers": 2,
}


def _shrink(c: dict, layers: int) -> dict:
    c = dict(c)
    n0 = c.get("num_hidden_layers", layers)
    for k, v in _SHRINK.items():
        if k in c and isinstance(c[k], int) and c[k] > 0:
            c[k] = min(c[k], v) if k not in ("num_experts_per_tok",) else min(c[k], 2)
    c["num_hidden_layers"] = layers
    for k, v in list(c.items()):        # per-layer lists (layer_types, mlp_only_layers ...)
        if isinstance(v, list) and len(v) == n0 and n0 != layers:
            c[k] = v[:: max(1, n0 // layers)][:layers] if k == "layer_types" else v[:layers]
    for k in ("text_config",):
        if isinstance(c.get(k), dict):
            c[k] = _shrink(c[k], layers)
    c.pop("quantization_config", None)
    return c


def tiny(model: str, out: str, layers: int = 2, seed: int = 0) -> Path:
    """Random-init small copy of ``model`` (same architecture + tokenizer) for fast compression/runtime tests."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    src, dst = Path(model), Path(out)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = _shrink(json.loads((src / "config.json").read_text()), layers)
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.manual_seed(seed)
    hc = AutoConfig.from_pretrained(str(dst))
    m = AutoModelForCausalLM.from_config(hc, dtype=torch.float32)
    with torch.no_grad():
        for n, p in m.named_parameters():       # well-conditioned random weights (norms = 1)
            if p.ndim >= 2:
                p.normal_(0, 0.02)
            elif "norm" in n:
                p.fill_(0.0 if getattr(hc, "model_type", "").startswith(("qwen3_5", "qwen3_next", "qwen4")) else 1.0)
    m.to(torch.bfloat16).save_pretrained(str(dst), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
               "added_tokens.json", "chat_template.jinja", "tokenizer.model", "generation_config.json"):
        if (src / fn).exists():
            shutil.copy(src / fn, dst / fn)
    (dst / "config.json").write_text(json.dumps({**json.loads((dst / "config.json").read_text()),
                                                 "snug_tiny_of": str(src.resolve())}, indent=1))
    return dst
