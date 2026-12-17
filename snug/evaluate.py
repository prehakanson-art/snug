"""``lbmac eval``: KL divergence (mean, p99), top-1 agreement and perplexity of the compressed model
vs the ORIGINAL on held-out WikiText-2 test tokens.

The BF16 original may not fit in GPU memory, so its final hidden states are computed by streaming
the original model block by block (torch/MPS, fp32 compute) over the whole eval batch and cached in
runs/<id>/eval/ref_*.npy (and runs/.baselines/<model>/ref_*.npy for baselines). Reference logits are
then produced chunk-wise with the original lm_head and compared against the compressed model's logits.

``lbmac baseline`` scores a standard MLX affine quantisation of the original model the same way (MLP /
expert linears at ``mlp_bits``, attention + embeddings + lm_head at ``other_bits``), for equal-size
comparisons.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from . import affine, calib, runs
from .arch import get_arch
from .plan import embed_head_bits
from .ckpt import Checkpoint
from .events import Progress


@torch.no_grad()
def stream_hidden(model_dir: str, tokens: np.ndarray, em, device="mps", layer_fn=None, embed=None) -> np.ndarray:
    """Final normed hidden states of the (optionally transformed) original model, block by block.

    layer_fn(lw, l) may replace weights in the loaded layer dict (fake quantisation); embed overrides
    the input embedding matrix.
    """
    ck = Checkpoint(model_dir)
    arch = get_arch(ck.config)
    dev = torch.device(device if torch.backends.mps.is_available() else "cpu")
    nseq, T = tokens.shape
    ids = torch.from_numpy(tokens.astype(np.int64))
    emb = embed if embed is not None else ck.get(arch.embed_name, torch.float32, "cpu")
    x = arch.embed_stream(emb[ids]).to(dev)
    del emb
    cos, sin = arch.rope_cos_sin(T, dev)
    bs = max(1, 8192 // T)
    prog = Progress(em, "eval", None, arch.n_layers)
    for l in range(arch.n_layers):
        lw = arch.load_layer(ck, l, dev, torch.float32)
        if layer_fn is not None:
            lw = layer_fn(lw, l)
        for s in range(0, nseq, bs):
            x[s : s + bs] = arch.block_forward(lw, x[s : s + bs], cos, sin, ids=ids[s : s + bs])
        del lw
        if dev.type == "mps":
            torch.mps.empty_cache()
        prog.update(l + 1)
    x = arch.final_hidden(arch.final_weights(ck, dev), x)
    return x.cpu().numpy().astype(np.float32)


def reference_hidden(model_dir: str, tokens: np.ndarray, em, device="mps") -> np.ndarray:
    return stream_hidden(model_dir, tokens, em, device)


def _head_name(arch, ck) -> str:
    return arch.lm_head_name if (ck.has(arch.lm_head_name) and not arch.tie_embeddings) else arch.embed_name


def _ref_cached(ref_dir: str, tokens: np.ndarray, cache_dir: Path, em) -> np.ndarray:
    nseq, T = tokens.shape
    key = hashlib.sha1(f"{Path(ref_dir).resolve()}|{nseq}x{T}|{tokens[:, :8].tobytes().hex()}".encode()).hexdigest()[:12]
    cache = cache_dir / f"ref_{key}.npy"
    em.emit("stage", stage="eval", layer=None, message=f"reference hidden states ({nseq}x{T} tokens)")
    if cache.exists():
        return np.load(cache)
    href = reference_hidden(ref_dir, tokens, em)
    np.save(cache, href)
    return href


def _metrics(tokens: np.ndarray, href: np.ndarray, head_ref: mx.array, logits_fn, em, labels=None,
             eval_set: str | None = None) -> dict:
    """logits_fn(s) -> compressed logits [T, V] (mx, float32) for eval sequence s.
    labels: optional domain name per sequence -> adds per-domain metrics under "domains"."""
    nseq, T = tokens.shape
    kls, agree, nll_c, nll_r = [], [], [], []
    prog = Progress(em, "eval", None, nseq)
    for s in range(nseq):
        lc = logits_fn(s)[:-1]
        lr = (mx.array(href[s, :-1]).astype(mx.float16) @ head_ref.T).astype(mx.float32)
        lpc = lc - mx.logsumexp(lc, axis=-1, keepdims=True)
        lpr = lr - mx.logsumexp(lr, axis=-1, keepdims=True)
        kl = (mx.exp(lpr) * (lpr - lpc)).sum(-1)
        lab = mx.array(tokens[s, 1:].astype(np.int32))
        nc = -mx.take_along_axis(lpc, lab[:, None], axis=-1)[:, 0]
        nr = -mx.take_along_axis(lpr, lab[:, None], axis=-1)[:, 0]
        ag = (mx.argmax(lc, -1) == mx.argmax(lr, -1)).astype(mx.float32)
        mx.eval(kl, nc, nr, ag)
        kls.append(np.array(kl))
        nll_c.append(np.array(nc))
        nll_r.append(np.array(nr))
        agree.append(np.array(ag))
        prog.update(s + 1)
    out = dict(
        kld_mean=float(np.concatenate(kls).mean()),
        kld_p99=float(np.percentile(np.concatenate(kls), 99)),
        top1_agree=float(np.concatenate(agree).mean()),
        ppl=float(np.exp(np.concatenate(nll_c).mean())),
        ppl_reference=float(np.exp(np.concatenate(nll_r).mean())),
        tokens=int(sum(k.size for k in kls)),
        seq_len=T,
    )
    if labels is not None:
        dom = {}
        for name in dict.fromkeys(labels):
            ix = [i for i, lab in enumerate(labels) if lab == name]
            k = np.concatenate([kls[i] for i in ix])
            dom[name] = dict(kld_mean=float(k.mean()), kld_p99=float(np.percentile(k, 99)),
                             top1_agree=float(np.concatenate([agree[i] for i in ix]).mean()),
                             ppl=float(np.exp(np.concatenate([nll_c[i] for i in ix]).mean())),
                             ppl_reference=float(np.exp(np.concatenate([nll_r[i] for i in ix]).mean())),
                             tokens=int(k.size))
        out["domains"] = dom
        out["eval_set"] = eval_set or "mix"
    return out


def _eval_tokens(tok, n_tokens, seq_len, eval_set):
    r = calib.eval_tokens(tok, n_tokens, seq_len, eval_set)
    return (r, None) if eval_set == "wikitext2" else r


def evaluate(run: str, em, reference: str | None = None, n_tokens: int = 16384, seq_len: int = 1024,
             eval_set: str = "wikitext2"):
    from transformers import AutoTokenizer

    from .runtime.model import LBNLModel

    rd = runs.run_dir(run)
    rj = runs.read_json(rd / "run.json") or {}
    ref_dir = reference or rj.get("model")
    md = rd / "model"
    if not (md / "littlebit_nl.json").exists():
        raise SystemExit(f"{md} has no littlebit_nl.json (run not finished?)")
    tok = AutoTokenizer.from_pretrained(str(md))
    tokens, labels = _eval_tokens(tok, n_tokens, seq_len, eval_set)
    ed = rd / "eval"
    ed.mkdir(exist_ok=True)
    href = _ref_cached(ref_dir, tokens, ed, em)
    ck = Checkpoint(ref_dir)
    arch = get_arch(ck.config)
    head = mx.array(ck.get(_head_name(arch, ck), torch.float32, "cpu").numpy().astype(np.float16))
    em.emit("stage", stage="eval", layer=None, message="compressed model forward")
    model = LBNLModel(md)

    def logits_fn(s):
        ids = mx.array(tokens[s : s + 1])
        return model.logits(model.hidden(ids, model.new_cache())[0])

    res = dict(run_id=rd.name, **_metrics(tokens, href, head, logits_fn, em, labels, eval_set), reference=str(ref_dir))
    meta = model.meta
    if meta.get("avg_bits_experts") is not None:
        res["avg_bits_experts"] = round(float(meta["avg_bits_experts"]), 4)
    res["model_gb"] = round(sum(f.stat().st_size for f in md.glob("*.safetensors")) / 1e9, 4)
    eval_id = time.strftime("%Y%m%d-%H%M%S")
    (ed / f"{eval_id}.json").write_text(json.dumps(dict(res, ts=time.time()), indent=1))
    em.emit("eval_result", **res)
    return res


# ----------------------------------------------------------------------------- affine baselines

def _fq(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """MLX affine fake-quant of [..., out, in] (groups along the input dim)."""
    if bits >= 16:
        return w
    shp = w.shape
    _, deq = affine.quantize(w.reshape(-1, shp[-1]), bits, group)
    return deq.reshape(shp).to(w.device)


def evaluate_affine(model: str, em, mlp_bits: int = 4, other_bits: int = 8, group_size: int = 64,
                    mlp_group_size: int | None = None, n_tokens: int = 16384, seq_len: int = 1024,
                    eval_set: str = "wikitext2", mixer_bits: int | None = None, embed_bits: int | None = None,
                    head_bits: int | None = None):
    """Score standard MLX affine quantisation of the original model (same eval as ``evaluate``).

    mixer_bits: bits for the token-mixer linears LittleBit-NL codes on this arch (Qwen3.5 DeltaNet / attention;
    ``arch.mixer_stages``), group mlp_group_size, so a "regular B-bit" baseline covers the same tensors as a
    LittleBit run. None: they get other_bits like any attention."""
    from transformers import AutoTokenizer

    mg = mlp_group_size or group_size
    ck = Checkpoint(model)
    arch = get_arch(ck.config)
    tok = AutoTokenizer.from_pretrained(model)
    tokens, labels = _eval_tokens(tok, n_tokens, seq_len, eval_set)
    bd = runs.RUNS / ".baselines" / Path(model).name
    bd.mkdir(parents=True, exist_ok=True)
    href = _ref_cached(model, tokens, bd, em)

    def layer_fn(lw, l):
        mix = {p for st in arch.mixer_stages(l) for p in st} if mixer_bits is not None else set()
        for spec in arch.attn_specs(l):
            if spec.proj in mix:
                lw[spec.proj] = _fq(lw[spec.proj], mixer_bits, mg)
            else:
                lw[spec.proj] = _fq(lw[spec.proj], other_bits, group_size)
        for key in ("mlp_gate", "mlp_up", "mlp_down", "experts_gate", "experts_up", "experts_down"):
            if key in lw:
                lw[key] = _fq(lw[key], mlp_bits, mg)
        if "router" in lw:
            lw["router"] = lw["router"].half().float()
        return lw

    eb, hb = embed_head_bits(other_bits, embed_bits, head_bits, arch.tie_embeddings)
    emb = _fq(ck.get(arch.embed_name, torch.float32, "cpu"), eb, group_size)
    em.emit("stage", stage="eval", layer=None, message=f"affine baseline forward (mlp {mlp_bits}-bit g{mg})")
    hq = stream_hidden(model, tokens, em, layer_fn=layer_fn, embed=emb)
    hn = _head_name(arch, ck)
    head_q = emb if hn == arch.embed_name else _fq(ck.get(hn, torch.float32, "cpu"), hb, group_size)
    head_q = mx.array(head_q.numpy().astype(np.float16))
    head = mx.array(ck.get(hn, torch.float32, "cpu").numpy().astype(np.float16))

    def logits_fn(s):
        return (mx.array(hq[s]).astype(mx.float16) @ head_q.T).astype(mx.float32)

    name = f"affine-mlp{mlp_bits}g{mg}-other{other_bits}g{group_size}" if mlp_bits < 16 else \
        f"mlp16-other{other_bits}g{group_size}"
    if mixer_bits is not None:
        name += f"-mixer{mixer_bits}"
    if (eb, hb) != (other_bits, other_bits):
        name += f"-emb{eb}-head{hb}"
    if eval_set != "wikitext2":
        name += f"-{eval_set}"
    res = dict(run_id=f"baseline:{Path(model).name}:{name}", **_metrics(tokens, href, head, logits_fn, em, labels, eval_set),
               reference=str(model),
               avg_bits_experts=(mlp_bits + 32.0 / mg) if mlp_bits < 16 else 16.0)
    (bd / f"{name}.json").write_text(json.dumps(dict(res, ts=time.time()), indent=1))
    em.emit("eval_result", **res)
    return res
