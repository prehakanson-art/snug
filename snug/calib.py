"""Calibration / evaluation token sets.

Calibration (default): WikiText-2 (raw) train + a C4 (en) validation-shard sample, mixed 50/50,
random windows of seq_len tokens. Evaluation: the WikiText-2 test split (held out), contiguous.
Datasets are downloaded once into <repo>/data/.

Extra domains (``mix`` = wikitext2+c4+chat+code+zh+math). MoE experts specialise: on English
wiki/web text 8-13 of Qwen3-30B-A3B's 128 experts per layer are never routed to, so calibrating
on English alone gives the code / Chinese / math experts no Hessian and almost no bits.
  chat : HuggingFaceH4/ultrachat_200k test_sft (81 MB, MIT), rendered with the model's chat template
  code : codeparrot/codeparrot-clean-valid, one shard (142 MB, Python files from GitHub)
  zh   : allenai/c4 multilingual zh validation shard 0 (36 MB, ODC-BY), spam-filtered (~1/3 kept)
  math : openai/gsm8k train (calibration) / test (evaluation) (3 MB, MIT)
Each domain's documents are split deterministically: the first 80% for calibration, the last 20%
held out for ``eval --eval-set mix``.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SNUG_DATA") or os.environ.get("LBMAC_DATA") or (REPO / "data"))


def _wikitext(split: str) -> str:
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / f"wikitext2_{split}.txt"
    if cache.exists():
        return cache.read_text()
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split, cache_dir=str(DATA / "hf"))
    text = "\n\n".join(ds["text"])
    cache.write_text(text)
    return text


def _c4(max_docs: int = 20000) -> str:
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / "c4_val_sample.txt"
    if cache.exists():
        return cache.read_text()
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset",
                        cache_dir=str(DATA / "hf"))
    docs = []
    with gzip.open(p, "rt") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                break
            docs.append(json.loads(line)["text"])
    text = "\n\n".join(docs)
    cache.write_text(text)
    return text


DOMAINS = ("chat", "code", "zh", "math")
CALIB_FRAC = 0.8


def _domain_docs(name: str, tokenizer=None) -> list[str]:
    """All documents of an extra domain (cached as JSON in data/), in a fixed order."""
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / f"{name}_docs.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from huggingface_hub import hf_hub_download

    hub = dict(repo_type="dataset", cache_dir=str(DATA / "hf"))
    if name == "chat":
        import pyarrow.parquet as pq

        p = hf_hub_download("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet", **hub)
        rows = pq.read_table(p, columns=["messages"]).to_pylist()
        # rendered later with the model's own chat template; keep the raw messages
        docs = [json.dumps(r["messages"]) for r in rows]
    elif name == "code":
        p = hf_hub_download("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", **hub)
        docs = []
        with gzip.open(p, "rt") as f:
            for line in f:
                docs.append(json.loads(line)["content"])
                if len(docs) >= 20000:
                    break
    elif name == "zh":
        p = hf_hub_download("allenai/c4", "multilingual/c4-zh-validation.tfrecord-00000-of-00002.json.gz", **hub)
        docs = []
        with gzip.open(p, "rt") as f:
            for line in f:
                docs.append(json.loads(line)["text"])
                if len(docs) >= 20000:
                    break
    elif name == "math":
        import pyarrow.parquet as pq

        docs = []
        for split in ("train", "test"):
            p = hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", **hub)
            for r in pq.read_table(p).to_pylist():
                docs.append(f"Question: {r['question']}\nAnswer: {r['answer']}")
            if split == "train":
                ntrain = len(docs)
        # keep gsm8k's own split: calibrate on train, hold out test
        (DATA / "math_ntrain.txt").write_text(str(ntrain))
    else:
        raise ValueError(f"unknown domain {name}")
    cache.write_text(json.dumps(docs))
    return docs


_ZH_SPAM = None


def _zh_ok(d: str) -> bool:
    """C4-zh is mostly SEO / gambling spam: keep longer documents that are mostly CJK and spam-free."""
    import re

    global _ZH_SPAM
    if _ZH_SPAM is None:
        _ZH_SPAM = (re.compile(r"[\u4e00-\u9fff]"), re.compile(r"赌|博彩|彩票|娱乐城|澳门|真人|棋牌|【.】|色情|代孕|六合"))
    cjk, spam = _ZH_SPAM
    s = d.replace(" ", "").replace("\n", "")
    return len(s) >= 300 and not spam.search(d) and len(cjk.findall(s)) / len(s) > 0.6


def domain_text(name: str, part: str, tokenizer=None) -> str:
    """Concatenated text of a domain's calibration ('calib') or held-out ('eval') documents."""
    docs = _domain_docs(name)
    if name == "zh":
        docs = [d for d in docs if _zh_ok(d)]
    if name == "math":
        cut = int((DATA / "math_ntrain.txt").read_text()) if (DATA / "math_ntrain.txt").exists() else 7473
    else:
        cut = int(len(docs) * CALIB_FRAC)
    sel = docs[:cut] if part == "calib" else docs[cut:]
    if name == "chat":
        if tokenizer is None or not getattr(tokenizer, "chat_template", None):
            sel = ["\n".join(f"{m['role']}: {m['content']}" for m in json.loads(d)) for d in sel]
        else:
            sel = [tokenizer.apply_chat_template(json.loads(d), tokenize=False) for d in sel]
    return "\n\n".join(sel)


def _windows(ids: np.ndarray, n_seq: int, seq_len: int, rng) -> np.ndarray:
    if len(ids) < seq_len + 1:
        reps = (seq_len + 1) // max(1, len(ids)) + 1
        ids = np.tile(ids, reps)
    starts = rng.integers(0, len(ids) - seq_len, size=n_seq)
    return np.stack([ids[s : s + seq_len] for s in starts]).astype(np.int32)


def calibration_tokens(tokenizer, n_tokens: int, seq_len: int, source: str = "wikitext2+c4", seed: int = 0,
                       vocab_size: int | None = None) -> np.ndarray:
    n_seq = max(1, n_tokens // seq_len)
    rng = np.random.default_rng(seed)
    if source == "random":
        return rng.integers(0, vocab_size or 32000, size=(n_seq, seq_len)).astype(np.int32)
    parts = []
    if source == "mix":
        source = "wikitext2+c4+" + "+".join(DOMAINS)
    srcs = source.split("+")
    per = [n_seq // len(srcs)] * len(srcs)
    per[0] += n_seq - sum(per)
    for src, cnt in zip(srcs, per):
        if cnt == 0:
            continue
        if src == "wikitext2":
            text = _wikitext("train")
        elif src == "c4":
            text = _c4()
        elif src in DOMAINS:
            text = domain_text(src, "calib", tokenizer)
        else:
            raise ValueError(f"unknown calibration source {src}")
        # tokenise a prefix large enough for random windows
        need_chars = min(len(text), max(cnt * seq_len * 8, 2_000_000))
        ids = np.array(tokenizer(text[:need_chars], add_special_tokens=False)["input_ids"], dtype=np.int64)
        parts.append(_windows(ids, cnt, seq_len, rng))
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


def _contiguous(tokenizer, text: str, n_seq: int, seq_len: int) -> np.ndarray:
    need = min(len(text), max(n_seq * seq_len * 8, 200_000))
    ids = np.array(tokenizer(text[:need], add_special_tokens=False)["input_ids"], dtype=np.int64)
    if len(ids) < n_seq * seq_len and need < len(text):
        ids = np.array(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
    n_seq = min(n_seq, len(ids) // seq_len)
    return ids[: n_seq * seq_len].reshape(n_seq, seq_len).astype(np.int32)


CHAT_LONG_SKIP = 50   # held-out conversations the mix eval's contiguous chat windows come from; chat_long skips them


def chat_long_tokens(tokenizer, n_seq: int, seq_len: int, part: str = "eval") -> np.ndarray:
    """Whole multi-turn conversations (UltraChat, rendered with the model's chat template) of at least seq_len tokens,
    one per sequence, each starting at the conversation's first token. Long assistant replies show drift in a
    model's running state (Gated DeltaNet), which short or mid-document windows miss. part "eval": held-out
    conversations (after the first CHAT_LONG_SKIP); "calib": the calibration part, for sensitivity measurements."""
    docs = _domain_docs("chat")
    cut = int(len(docs) * CALIB_FRAC)
    sel = docs[cut + CHAT_LONG_SKIP:] if part == "eval" else docs[:cut]
    out = []
    for d in sel:
        msgs = json.loads(d)
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(msgs, tokenize=False)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= seq_len:
            out.append(ids[:seq_len])
            if len(out) == n_seq:
                break
    if len(out) < n_seq:
        raise ValueError(f"only {len(out)} conversations of >= {seq_len} tokens in the {part} part")
    return np.array(out, dtype=np.int32)


def eval_tokens(tokenizer, n_tokens: int, seq_len: int, eval_set: str = "wikitext2"):
    """Held-out evaluation tokens [n_seq, seq_len].

    eval_set "wikitext2": the WikiText-2 test split (returns the array).
    eval_set "mix": equal shares of WikiText-2 test + the held-out chat / code / zh / math documents;
    returns (tokens, domain name per sequence).
    eval_set "chat_long": whole held-out conversations of >= seq_len tokens (use seq_len 2048); returns
    (tokens, labels).
    """
    n_seq = max(1, n_tokens // seq_len)
    if eval_set == "wikitext2":
        text = _wikitext("test")
        ids = np.array(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
        if len(ids) < n_seq * seq_len:
            n_seq = len(ids) // seq_len
        return ids[: n_seq * seq_len].reshape(n_seq, seq_len).astype(np.int32)
    if eval_set == "chat_long":
        t = chat_long_tokens(tokenizer, n_seq, seq_len, "eval")
        return t, ["chat_long"] * len(t)
    if eval_set != "mix":
        raise ValueError(f"unknown eval set {eval_set}")
    names = ("wikitext2",) + DOMAINS
    per = [n_seq // len(names)] * len(names)
    for i in range(n_seq - sum(per)):
        per[i] += 1
    parts, labels = [], []
    for name, cnt in zip(names, per):
        text = _wikitext("test") if name == "wikitext2" else domain_text(name, "eval", tokenizer)
        t = _contiguous(tokenizer, text, cnt, seq_len)
        parts.append(t)
        labels += [name] * len(t)
    return np.concatenate(parts), labels
