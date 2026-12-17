"""``snug verify``: the test harness every runtime must pass (and the agent's feedback signal).

Checks, in order (each reports pass/fail + numbers, JSON with ``--json``):

1. ``decode``      the portable torch trellis decoder is bit-exact with the numpy reference on real codes
2. ``affine``      the portable affine dequantiser matches MLX (only where MLX exists)
3. ``logits``      the runtime's logits match a straightforward fp32 reference forward (snug's own torch
                   implementation of the architecture, weights rebuilt from the pack): KLD + top-1 agreement
4. ``cache``       generating with the KV / state cache gives the same tokens as recomputing without it
5. ``generate``    greedy text comes out finite and non-empty
6. ``speed``       decode / prompt tok/s, compared with ``snug estimate`` (and recorded for calibration)

``--no-reference`` skips 3 (e.g. an architecture snug has no torch reference for); the runtime is then only
checked for self-consistency, and the report says so.
"""
from __future__ import annotations

import json
import math
import time
import traceback

import numpy as np
import torch

from . import calibration
from . import trellis as tr
from . import trellis_torch as tt
from .unpack import PackedModel

PROMPT = ("The Hadamard transform spreads outliers evenly across a weight matrix, which is why trellis codes can "
          "store each weight in about three bits. Explain in two sentences why that matters for a laptop:")


class _Ref:
    """fp32 reference forward via snug's arch.block_forward, layer by layer, weights from PackedModel."""

    def __init__(self, pm: PackedModel, device="cpu"):
        self.pm, self.a, self.dev = pm, pm.arch, torch.device(device)
        top = pm.top_state_dict()
        self.embed = top[self.a.embed_name]
        self.head = top.get(self.a.lm_head_name, self.embed)
        self.final = {k: top[n] for k, n in self.a.final_names().items()}

    def layer_lw(self, l: int) -> dict:
        a, pm = self.a, self.pm
        sd = pm.layer_state_dict(l)
        p = a.layer_prefix(l)
        lm = pm.meta["layers"][l]
        lw = {}
        for s in a.attn_specs(l):
            lw[s.proj] = sd.pop(s.name)
        if lm["moe"]:
            lw["router"] = sd.pop(a.router_spec(l).name).half().float()
            for proj in ("gate", "up", "down"):
                names = [next(s.name for s in a.expert_specs(l, e) if s.proj == proj) for e in range(lm["num_experts"])]
                lw["experts_" + proj] = torch.stack([sd.pop(n) for n in names])
        else:
            for s in a.mlp_specs(l):
                lw["mlp_" + s.proj] = sd.pop(s.name)
        int_keys = a.int_lw_keys(l)
        for n_, v in sd.items():
            lw[int_keys.get(n_, n_.split(p, 1)[1] if n_.startswith(p) else n_)] = v
        lw = {k: v.to(self.dev) for k, v in lw.items()}
        if getattr(a, "ple_layers", None) and l in a.ple_layers:      # the n-gram table stays in the original checkpoint
            from .ckpt import Checkpoint

            lw.update(a.external_lw(Checkpoint(pm.meta["external_source"]), l))
        return lw

    @torch.no_grad()
    def logits(self, ids: list[int]) -> torch.Tensor:
        a = self.a
        tid = torch.tensor([ids])
        x = a.embed_stream(self.embed[tid]).to(self.dev)
        cos, sin = a.rope_cos_sin(len(ids), self.dev)
        for l in range(a.n_layers):
            x = a.block_forward(self.layer_lw(l), x, cos, sin, ids=tid)
        h = a.final_hidden({k: v.to(self.dev) for k, v in self.final.items()}, x)
        return (h @ self.head.to(self.dev).T)[0].float().cpu()


def _kld(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(p_logits.double(), -1)
    lq = torch.log_softmax(q_logits.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def _thresholds(dtype) -> tuple[float, float]:
    """(max mean KLD, min top-1 agreement) for the runtime's compute dtype."""
    if dtype in (torch.float32, "float32", None):
        return 2e-4, 0.97
    return 6e-3, 0.85


def verify(run, runtime: str = "auto", device: str = "auto", em=None, reference: bool = True, gen_tokens: int = 48,
           max_ref_tokens: int = 48, opts: dict | None = None) -> dict:
    from . import hardware, runtimes
    from .estimate import estimate

    checks: list[dict] = []
    log = (lambda m: em.emit("log", level="info", message=m)) if em is not None else (lambda m: None)

    def add(name, ok, **info):
        checks.append(dict(name=name, passed=bool(ok), **info))
        log(f"{'PASS' if ok else 'FAIL'} {name} {json.dumps(info, default=str)[:300]}")

    pm = PackedModel(run)
    # 1. decode parity on real codes (first coded linear of the first and last layer, plus any 2-bit one)
    try:
        picks = []
        for l in sorted({0, pm.n_layers - 1}):
            cl = pm.coded_linears(l)
            picks += list(cl.values())[:1] + [c for c in cl.values() if c.k == 2][:1]
        worst = 0.0
        for c in picks:
            m = min(c.m, 64)
            codes = np.asarray(c.codes, np.uint32)[: m * (c.n // tr.CHUNK) * c.k]
            ref = tr.decode_ref(codes.reshape(m, c.n // tr.CHUNK, c.k), c.k, c.L)
            got = tt.decode(codes, c.k, m, c.n, c.L, dtype=torch.float32).numpy()
            worst = max(worst, float(np.abs(ref - got).max()))
        add("decode", worst == 0.0, max_abs_diff=worst, linears=len(picks))
    except Exception as e:
        add("decode", False, error=f"{type(e).__name__}: {e}")

    # 2. affine parity vs MLX
    from .host import has_mlx

    if has_mlx():
        try:
            import mlx.core as mx
            from safetensors.numpy import load_file

            from .affine import dequantize_np

            W = load_file(str(pm.dir / "layer_000.safetensors"))
            bits = pm.bits
            if not any(n.endswith(".scales") for n in W):      # every mixer is trellis-coded: the embedding is affine
                W = load_file(str(pm.dir / "model.safetensors"))
                bits = (pm.meta.get("embed") or {}).get("bits", pm.bits)
            b = next(n[: -len(".scales")] for n in W if n.endswith(".scales") and ("embed" in n or bits == pm.bits))
            got = dequantize_np(W[b + ".weight"], W[b + ".scales"], W[b + ".biases"], pm.gs, bits)
            ref = np.array(mx.dequantize(mx.array(W[b + ".weight"]), mx.array(W[b + ".scales"]),
                                         mx.array(W[b + ".biases"]), group_size=pm.gs, bits=bits).astype(mx.float32))
            rel = float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12))
            add("affine", rel < 2e-3, max_rel_diff=rel, tensor=b)
        except Exception as e:
            add("affine", False, error=f"{type(e).__name__}: {e}")

    # load the runtime
    t0 = time.time()
    try:
        info, runner = runtimes.load(run, runtime, device, **(opts or {}))
    except Exception as e:
        add("load", False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        return _finish(checks, None, em)
    add("load", True, runtime=info.name, seconds=round(time.time() - t0, 1),
        mode=getattr(runner, "mode", None), device=str(getattr(runner, "device", device)))
    tok = runner.tokenizer
    ids = tok(PROMPT)["input_ids"][:max_ref_tokens]

    # 3. logits vs reference
    rt_logits = None
    try:
        rt_logits = runner.logits(ids)
        finite = bool(torch.isfinite(rt_logits).all())
        if reference:
            ref = _Ref(pm).logits(ids)
            kl = _kld(ref, rt_logits)
            top1 = float((ref.argmax(-1) == rt_logits.argmax(-1)).float().mean())
            max_kl, min_top1 = _thresholds(getattr(runner, "dtype", None))
            add("logits", finite and float(kl.mean()) < max_kl and top1 >= min_top1, kld_mean=float(kl.mean()),
                kld_max=float(kl.max()), top1=top1, tokens=len(ids), limit_kld=max_kl, limit_top1=min_top1)
        else:
            add("logits", finite, finite=finite, note="no reference (--no-reference): only finiteness checked")
    except NotImplementedError as e:
        add("logits", True, skipped=str(e))
    except Exception as e:
        add("logits", False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])

    # 4/5/6: cached generation vs recompute, text, speed
    try:
        out, times = [], []
        t_first = None
        for i, (t, dt) in enumerate(runner.generate(ids, gen_tokens, 0.0)):
            out.append(int(t))
            (times.append(dt) if i else None)
            t_first = dt if i == 0 else t_first
        n_chk = min(8, len(out) - 1)
        full = runner.logits(ids + out[:n_chk])
        re_pred = full[len(ids) - 1 : len(ids) - 1 + n_chk].argmax(-1).tolist()
        agree = sum(int(a == b) for a, b in zip(re_pred, out[:n_chk])) / max(1, n_chk)
        add("cache", agree >= 0.75, agreement=agree, checked=n_chk)
        text = tok.decode(out, skip_special_tokens=True)
        add("generate", len(text.strip()) > 0, text=text[:200], tokens=len(out))
        dec = len(times) / sum(times) if times else 0.0
        hw = hardware.detect()
        try:
            from .ckpt import Checkpoint

            est = estimate(pm.arch, Checkpoint(pm.dir), float(pm.meta.get("avg_bits_experts") or 3.0), hw,
                           info.name if info.name in ("mlx", "torch", "torch-dense") else "fused")
            est_mid = est.tok_s[1]
        except Exception:
            est_mid = None
        add("speed", dec > 0, decode_tok_s=round(dec, 2), prompt_tok_s=round(len(ids) / t_first, 1) if t_first else None,
            estimate_tok_s=round(est_mid, 2) if est_mid else None, machine=hw.key,
            mem_gb=round(runner.memory_gb() or 0, 2) if hasattr(runner, "memory_gb") else None)
        if est_mid and dec > 0 and len(times) >= 8:
            calibration.record(hw.key, info.name, pm.dir.parent.name, pm.arch.n_experts > 0, est_mid, dec,
                               params=pm.arch.param_counts()["total"], source="verify")
    except Exception as e:
        add("generate", False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
    return _finish(checks, info.name, em)


def _finish(checks, runtime, em) -> dict:
    res = dict(runtime=runtime, passed=all(c["passed"] for c in checks), checks=checks)
    if em is not None:
        em.emit("verify_result", **res)
        if not em.json_mode:
            print(f"\n  verify ({runtime}): {'PASSED' if res['passed'] else 'FAILED'}")
            for c in checks:
                extra = {k: v for k, v in c.items() if k not in ("name", "passed", "trace")}
                print(f"   {'ok ' if c['passed'] else 'BAD'} {c['name']:<9} {json.dumps(extra, default=str)[:160]}")
            print()
    return res


def arch_check(model: str, em=None, tokens: int = 24, device: str = "cpu") -> dict:
    """snug's arch (torch forward from the original checkpoint) vs transformers, on the same weights.

    Use it on a ``snug tiny`` copy when adding an arch plugin: KLD ~1e-6 means the plugin's forward is right.
    """
    from transformers import AutoModelForCausalLM

    from .arch import get_arch
    from .ckpt import Checkpoint

    ck = Checkpoint(model)
    a = get_arch(ck.config)
    rng = np.random.default_rng(0)
    ids = rng.integers(0, min(a.vocab, 32000), size=tokens).tolist()
    dev = torch.device(device)
    with torch.no_grad():
        tid = torch.tensor([ids])
        x = a.embed_stream(ck.get(a.embed_name, torch.float32, dev)[tid])
        cos, sin = a.rope_cos_sin(len(ids), dev)
        for l in range(a.n_layers):
            lw = a.load_layer(ck, l, dev)
            lw.update(a.external_lw(ck, l))
            for n_, key in a.int_lw_keys(l).items():
                lw[key] = ck.get(n_).to(dev)
            x = a.block_forward(lw, x, cos, sin, ids=tid)
        h = a.final_hidden(a.final_weights(ck, dev), x)
        head = ck.get(a.embed_name if a.tie_embeddings else a.lm_head_name, torch.float32, dev)
        ours = (h @ head.T)[0].float().cpu()
        hf = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
        ref = hf(input_ids=tid).logits[0].float()
    kl = _kld(ref, ours)
    top1 = float((ref.argmax(-1) == ours.argmax(-1)).float().mean())
    res = dict(model=model, arch=a.model_type, kld_mean=float(kl.mean()), kld_max=float(kl.max()), top1=top1,
               passed=bool(float(kl.mean()) < 1e-4 and top1 >= 0.95))
    if em is not None:
        em.emit("arch_check", **res)
    return res
