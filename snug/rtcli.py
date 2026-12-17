"""chat / bench for any runtime in the registry (torch, plugins). The MLX path keeps its own richer versions in
runtime/generate.py (speculative decoding, SSD tier stats)."""
from __future__ import annotations

import json
import sys
import time

from . import calibration, hardware, runtimes
from .unpack import PackedModel


def _stop_ids(tok) -> set:
    ids = set()
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>", "<|end_of_text|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(i)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


def _chat_ids(tok, messages) -> list[int]:
    if getattr(tok, "chat_template", None):
        try:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return tok(text, add_special_tokens=False)["input_ids"]
    return tok("\n".join(m["content"] for m in messages))["input_ids"]


def _log(em, m):
    if em.json_mode:
        em.emit("log", level="info", message=m)
    else:
        sys.stderr.write(m + "\n")


def chat(run, em, runtime="auto", device="auto", prompt=None, max_tokens=256, temperature=0.7):
    info, r = runtimes.load(run, runtime, device, log=lambda m: _log(em, m)) if runtime != "mlx" else \
        runtimes.load(run, runtime, device)
    tok = r.tokenizer
    stops = _stop_ids(tok)
    history = []

    def respond(user):
        history.append({"role": "user", "content": user})
        ids = _chat_ids(tok, history)
        out, t_start = [], time.perf_counter()
        printed = ""
        for i, (t, _) in enumerate(r.generate(ids, max_tokens, temperature, stop_ids=stops)):
            if t in stops:
                break
            out.append(t)
            text = tok.decode(out, skip_special_tokens=True)
            if not em.json_mode:
                sys.stdout.write(text[len(printed):])
                sys.stdout.flush()
            printed = text
        dt = time.perf_counter() - t_start
        history.append({"role": "assistant", "content": printed})
        if em.json_mode:
            em.emit("chat_response", text=printed, tokens=len(out), seconds=round(dt, 2), runtime=info.name)
        else:
            sys.stdout.write(f"\n  [{len(out)} tokens, {len(out) / max(dt, 1e-9):.1f} tok/s, {info.name}]\n")
        return printed

    if prompt is not None:
        respond(prompt)
        return
    if not em.json_mode:
        sys.stderr.write(f"snug chat ({info.name} on {getattr(r, 'device', '?')}); Ctrl-D to quit\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if em.json_mode:
            try:
                req = json.loads(line)
                history[:] = req.get("history", history)
                line = req.get("prompt", "")
            except json.JSONDecodeError:
                pass
        else:
            sys.stdout.write("\n")
        respond(line)
        if not em.json_mode:
            sys.stdout.write("\n> ")
            sys.stdout.flush()


def bench(run, em, runtime="auto", device="auto", prompt_tokens=128, gen_tokens=32):
    from .estimate import estimate
    from .ckpt import Checkpoint

    info, r = runtimes.load(run, runtime, device, log=lambda m: _log(em, m)) if runtime != "mlx" else \
        runtimes.load(run, runtime, device)
    tok = r.tokenizer
    text = ("The history of portable computing is a story of fitting more into less: smaller chips, denser "
            "memory and, lately, compressed neural networks. ") * 64
    ids = tok(text)["input_ids"][:prompt_tokens]
    for _ in r.generate(ids[:8], 2, 0.0):     # warm up
        pass
    times, t_prefill = [], None
    for i, (_, dt) in enumerate(r.generate(ids, gen_tokens + 1, 0.0)):
        if i == 0:
            t_prefill = dt
        else:
            times.append(dt)
    dec = len(times) / sum(times) if times else 0.0
    pm = PackedModel(run)
    hw = hardware.detect()
    est_rt = info.name if info.name in ("mlx", "torch", "torch-dense") else "fused"
    try:
        est = estimate(pm.arch, Checkpoint(pm.dir), float(pm.meta.get("avg_bits_experts") or 3.0), hw, est_rt,
                       ctx=len(ids) + gen_tokens)
        est_mid = est.tok_s[1]
    except Exception:
        est_mid = None
    res = dict(run_id=pm.dir.parent.name, runtime=info.name, device=str(getattr(r, "device", "")),
               mode=getattr(r, "mode", None), decode_tok_s=round(dec, 3),
               prompt_tok_s=round(len(ids) / t_prefill, 1) if t_prefill else None,
               peak_gb=round(r.memory_gb() or 0, 2) if hasattr(r, "memory_gb") else None,
               estimate_tok_s=round(est_mid, 3) if est_mid else None, machine=hw.key)
    if est_mid and dec:
        calibration.record(hw.key, info.name, pm.dir.parent.name, pm.arch.n_experts > 0, est_mid, dec,
                           params=pm.arch.param_counts()["total"], source="bench")
    em.emit("bench_result", **res)
    return res
