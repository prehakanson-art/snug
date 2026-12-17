"""Generation, chat and benchmark on top of the MLX LittleBit-NL runtime."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .. import runs
from .model import LBNLModel


def load(run: str, low_memory: bool | None = None, mtp: bool = False):
    rd = runs.run_dir(run)
    md = rd / "model"
    if not (md / "littlebit_nl.json").exists():
        raise SystemExit(f"{md} has no littlebit_nl.json (run not finished?)")
    from transformers import AutoTokenizer

    model = LBNLModel(md, low_memory=low_memory, mtp=mtp)
    tok = AutoTokenizer.from_pretrained(str(md))
    return rd, model, tok


def sample(logits: mx.array, temperature: float, top_p: float = 0.95) -> mx.array:
    if temperature <= 0:
        return mx.argmax(logits, axis=-1)
    logits = logits / temperature
    if top_p < 1.0:
        probs = mx.softmax(logits, axis=-1)
        order = mx.argsort(-probs, axis=-1)
        sp = mx.take_along_axis(probs, order, axis=-1)
        cum = mx.cumsum(sp, axis=-1)
        keep = (cum - sp) < top_p
        sp = mx.where(keep, sp, 0.0)
        choice = mx.random.categorical(mx.log(sp + 1e-20), axis=-1)
        return mx.take_along_axis(order, choice[..., None], axis=-1)[..., 0]
    return mx.random.categorical(logits, axis=-1)


def _step(model: LBNLModel, tok: mx.array, caches, temperature: float) -> mx.array:
    return sample(model(tok.reshape(1, 1), caches)[:, -1, :], temperature)


def generate(model: LBNLModel, prompt_ids: list[int], max_tokens: int, temperature: float = 0.0, stop_ids=()):
    """Yields (token_id, seconds) -- prefill first, then one token per step.

    Decode is pipelined: the graph for step n+1 is built and queued (mx.async_eval) before step n's token is
    read back, so Python graph building overlaps GPU work (~3 ms/token on Qwen3-30B-A3B). The step after a stop
    token is computed and discarded.
    """
    caches = model.new_cache()
    ids = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    tok = sample(model.last_logits(ids, caches), temperature)
    mx.eval(tok)
    t_prev = time.perf_counter()
    first = int(tok.item())
    yield first, t_prev - t0
    if max_tokens <= 1 or first in stop_ids:
        return
    nxt = _step(model, tok, caches, temperature)
    mx.async_eval(nxt)
    for i in range(max_tokens - 1):
        tok = nxt
        if i < max_tokens - 2:
            nxt = _step(model, tok, caches, temperature)
            mx.async_eval(nxt)
        t = int(tok.item())
        now = time.perf_counter()
        yield t, now - t_prev
        t_prev = now
        if t in stop_ids:
            return


def _probs(logits: mx.array, temperature: float, top_p: float) -> mx.array:
    """[N, V] logits -> the distribution sample() draws from (temperature, then top-p), [N, V] float32."""
    p = mx.softmax(logits.astype(mx.float32) / temperature, axis=-1)
    if top_p < 1.0:
        order = mx.argsort(-p, axis=-1)
        sp = mx.take_along_axis(p, order, axis=-1)
        keep = (mx.cumsum(sp, axis=-1) - sp) < top_p
        p = p * mx.take_along_axis(keep, mx.argsort(order, axis=-1), axis=-1)
        p = p / p.sum(axis=-1, keepdims=True)
    return p


def generate_spec(model: LBNLModel, prompt_ids: list[int], max_tokens: int, temperature: float = 0.0, stop_ids=(),
                  k: int = 2, drafter=None, top_p: float = 0.95, stats: dict | None = None):
    """Self-speculative decoding: the MTP head drafts k tokens, one (k+1)-token pass of the model checks them.
    Same interface as generate() (yields (token_id, seconds); a round's time is split over its tokens).

    Greedy: each round keeps the drafts up to the first one the model disagrees with, plus the model's own next
    token, so the output is the model's greedy output (up to fp rounding between the 1-token and the (k+1)-token
    passes). temperature > 0: speculative sampling with a deterministic draft -- draft d is kept with probability
    p(d), otherwise the token is drawn from p with d removed -- which samples exactly from p.
    Rejected drafts are dropped from the caches (KV offsets, DeltaNet replay; see DeltaCache.rewind).
    """
    from .model import DeltaCache
    from .mtp import MTPDrafter

    caches = model.new_cache()
    ids = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    H = model.hidden(ids, caches)
    xi = int(sample(model.logits(H[:, -1, :]), temperature, top_p).item())
    t_prev = time.perf_counter()
    yield xi, t_prev - t0
    if max_tokens <= 1 or xi in stop_ids:
        return
    dr = drafter if drafter is not None else MTPDrafter(model)
    for c in caches:
        if isinstance(c, DeltaCache) or hasattr(c, "qsa_hist"):
            c.track = True
        if getattr(c, "ple", None) is not None:
            c.ple.track = True
    dr.feed(list(prompt_ids[1:]) + [xi], model.mtp_input(H))
    del H
    n, rounds, acc = 1, 0, 0
    try:
        while n < max_tokens:
            d = dr.propose(k)
            Hv = model.hidden(mx.concatenate([mx.array([xi], dtype=mx.int32), d]).reshape(1, k + 1), caches)
            lv = model.logits(Hv)[0]                                    # [k+1, V]
            if temperature <= 0:
                y = mx.argmax(lv, axis=-1)
                mx.eval(y, d)
                y, dl = y.tolist(), d.tolist()
                a = 0
                while a < k and dl[a] == y[a]:
                    a += 1
                new = y[: a + 1]
            else:
                p = _probs(lv, temperature, top_p)
                pd = mx.take_along_axis(p[:k], d[:, None], axis=-1)[:, 0]
                u = mx.random.uniform(shape=(k,))
                hit = mx.arange(p.shape[-1])[None, :] == d[:, None]
                r = mx.random.categorical(mx.log(mx.where(hit, 0.0, p[:k]) + 1e-30), axis=-1)
                bonus = mx.random.categorical(mx.log(p[k] + 1e-30))
                mx.eval(pd, u, r, bonus, d)
                ok = (np.array(u) < np.array(pd)).tolist()
                a = 0
                while a < k and ok[a]:
                    a += 1
                dl = d.tolist()
                new = dl[:a] + [int(r.tolist()[a]) if a < k else int(bonus.item())]
            model.rewind(caches, a + 1)
            dr.feed(new, model.mtp_input(Hv)[:, : a + 1])
            rounds += 1
            acc += a
            now = time.perf_counter()
            dt = (now - t_prev) / len(new)
            t_prev = now
            for t in new:
                yield t, dt
                n += 1
                if t in stop_ids or n >= max_tokens:
                    return
            xi = new[-1]
    finally:
        if stats is not None:
            stats.update(rounds=rounds, accepted=acc, drafted=rounds * k,
                         tokens_per_round=(acc + rounds) / rounds if rounds else None)


def _stop_ids(tok) -> set:
    s = set()
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            s.add(i)
    if tok.eos_token_id is not None:
        s.add(tok.eos_token_id)
    return s


def _chat_ids(tok, messages, thinking: bool):
    try:
        return tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=thinking, tokenize=True)
    except Exception:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return tok(text)["input_ids"]


def _respond(em, model, tok, messages, max_tokens, temperature, thinking, spec: int = 0):
    ids = _chat_ids(tok, messages, thinking)
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = list(ids)
    stop = _stop_ids(tok)
    out_ids, text_so_far = [], ""
    t_dec, n_dec = 0.0, 0
    gen = (generate_spec(model, ids, max_tokens, temperature, stop, k=spec) if spec > 0
           else generate(model, ids, max_tokens, temperature, stop))
    for i, (t, dt) in enumerate(gen):
        if i > 0:
            t_dec += dt
            n_dec += 1
        if t in stop:
            break
        out_ids.append(t)
        text = tok.decode(out_ids, skip_special_tokens=True)
        if text.endswith("�"):
            continue
        delta = text[len(text_so_far):]
        text_so_far = text
        if delta:
            em.emit("token", text=delta)
    tok_s = n_dec / t_dec if t_dec > 0 else None
    em.emit("done", tokens=len(out_ids), tok_s=tok_s)
    return text_so_far


def chat(run: str, em, prompt: str | None = None, max_tokens: int = 256, temperature: float = 0.7,
         low_memory: bool | None = None, spec: int = 0):
    """spec > 0: self-speculative decoding with the MTP head drafting `spec` tokens (needs `lbmac add-mtp`)."""
    rd, model, tok = load(run, low_memory, mtp=spec > 0)
    history = []
    if prompt is not None:
        _respond(em, model, tok, [{"role": "user", "content": prompt}], max_tokens, temperature, False, spec)
        if not em.json_mode:
            sys.stdout.write("\n")
        return
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            req = {"prompt": line}
        if req.get("reset"):
            history = []
        if "prompt" not in req:
            continue
        msgs = list(history) + [{"role": "user", "content": req["prompt"]}]
        reply = _respond(em, model, tok, msgs, int(req.get("max_tokens", max_tokens)),
                         float(req.get("temperature", temperature)), bool(req.get("thinking", False)), spec)
        if not em.json_mode:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if req.get("history", True):
            history = msgs + [{"role": "assistant", "content": reply}]


def bench(run: str, em, prompt_tokens: int = 512, gen_tokens: int = 128, low_memory: bool | None = None,
          spec: int = 0):
    """spec > 0 times self-speculative decoding (MTP drafts). The bench prompt repeats one sentence, which makes
    drafts unusually easy: use runs/.exp/spec_bench.py (natural chat prompts) for realistic speed-ups."""
    rd, model, tok = load(run, low_memory, mtp=spec > 0)
    gen_fn = (lambda m, ids, n, temp, st=None: generate_spec(m, ids, n, temp, k=spec, stats=st)) if spec > 0 else \
        (lambda m, ids, n, temp, st=None: generate(m, ids, n, temp))
    em.emit("stage", stage="bench", layer=None, message="warmup")
    text = ("The history of the Apple Silicon transition began in 2020, when the company announced that "
            "its Mac computers would move to in-house processors. ") * 64
    ids = tok(text)["input_ids"][:prompt_tokens]
    if len(ids) < prompt_tokens:
        ids = (ids * (prompt_tokens // max(1, len(ids)) + 1))[:prompt_tokens]
    # warm up kernels (compile) on a short prompt
    for _ in gen_fn(model, ids[:16], 4, 0.0):
        pass
    mx.reset_peak_memory()
    em.emit("stage", stage="bench", layer=None, message=f"prefill {len(ids)} + decode {gen_tokens}")
    times = []
    t_prefill = None
    stats = {}
    for i, (t, dt) in enumerate(gen_fn(model, ids, gen_tokens + 1, 0.0, stats)):
        if i == 0:
            t_prefill = dt
        else:
            times.append(dt)
    dec = len(times) / sum(times) if times else None
    res = dict(run_id=rd.name, decode_tok_s=round(dec, 2) if dec else None,
               prompt_tok_s=round(len(ids) / t_prefill, 1), peak_gb=round(mx.get_peak_memory() / 1e9, 3),
               context=len(ids) + len(times), low_memory=model.low_memory,
               cache_gb=round(mx.get_cache_memory() / 1e9, 3))
    if spec > 0:
        res.update(spec=spec, tokens_per_pass=round(stats["tokens_per_round"], 3) if stats.get("rounds") else None)
    if model.ssd is not None:
        res.update(ssd_hits=model.ssd.hits, ssd_misses=model.ssd.misses, ssd_load_s=round(model.ssd.load_s, 3))
    res["ts"] = time.time()
    (rd / "bench").mkdir(exist_ok=True)
    (rd / "bench" / f"{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(res, indent=1))
    del res["ts"]
    em.emit("bench_result", **res)
    return res
