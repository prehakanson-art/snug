"""MLX inference runtime for LittleBit-NL models (Qwen3 / Qwen3-MoE / Llama-family / Qwen3.5 hybrid).

* attention, embeddings, lm_head: MLX affine-quantised (mx.quantized_matmul), fp16 norms/router
* expert / MLP linears: LittleBit-NL (Hadamard-rotated binary low-rank base + trellis residual)
  - batch-1 decode: custom Metal kernels; all selected experts of a layer are gathered in one
    dispatch per projection group (gate+up fused into one "GU" group, down in a second). All-RAM MoE
    layers run fused: moe_pre -> GU matvec -> moe_mid -> down matvec -> moe_post (5 dispatches/layer),
    and attention uses one q|k|v matmul + the att_pre kernel (q/k norm + RoPE)
  - prefill (T > 1): lbnl_mm (trellis matmul over expert-sorted (token, expert) pairs, routing kept on
    the GPU); up to FEW_TOKENS tokens use the gathered matvec kernels. SSD-tier layers and groups with a
    LittleBit base fall back to dequantising to fp16 + mx.gather_mm (base applied in factored form)
* KV cache with step growth; SSD-tier experts loaded on demand into an LRU cache.
* Qwen3.5 hybrid layers: Gated DeltaNet (fused in_proj_qkv|z matmul, 4-tap causal conv with a carried tail,
  mlx-lm's gated-delta Metal kernel for the recurrence, gated RMSNorm) and gated full attention (fused
  q|gate|k|v matmul, partial RoPE, sigmoid output gate).
* Qwen3.8-Flash-Next (qwen4_exp, batch 1): hyper-connection residual streams (4 x hidden; fp16 low-rank mixes),
  the PLE n-gram layer (hashed rows read from the original checkpoint's 102 GB table by memmap, carried n-gram
  context and conv tail), the QSA indexer past 2051 tokens (pooled block keys carried in QSACache), sigmoid
  DeltaNet gate, and the shared expert as always-routed expert 512 (float32 router logits). Its layers all have
  SSD-tier experts: decode overlaps the RAM experts with the routing readback (_mlp_decode_ssd); prefill runs RAM
  experts through the trellis matmul and dequantises only the SSD ones (_mlp_prefill_mixed).
"""
from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from pathlib import Path

import mlx.core as mx
import numpy as np

from .. import kernels as K
from ..arch import get_arch


# ----------------------------------------------------------------------------- helpers

def qmm(x, q):
    return mx.quantized_matmul(x, q["w"], q["s"], q["b"], transpose=True, group_size=q["gs"], bits=q["bits"])


def unpack_signs_mx(P: mx.array, cols: int) -> mx.array:
    """packed uint32 [..., rows, words] -> fp16 +-1 [..., rows, cols]."""
    sh = mx.arange(32, dtype=mx.uint32)
    bits = (P[..., None] >> sh) & 1
    bits = bits.reshape(*P.shape[:-1], P.shape[-1] * 32)[..., :cols]
    return (1 - 2 * bits.astype(mx.float16)).astype(mx.float16)


class KVCache:
    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0
        self.last_T = 0

    def update(self, k, v):
        B, H, T, D = k.shape
        prev = self.offset
        if self.keys is None or prev + T > self.keys.shape[2]:
            n = ((T + self.step - 1) // self.step) * self.step
            nk = mx.zeros((B, H, n, D), k.dtype)
            nv = mx.zeros((B, H, n, D), v.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys[..., :prev, :], nk], axis=2)
                self.values = mx.concatenate([self.values[..., :prev, :], nv], axis=2)
            else:
                self.keys, self.values = nk, nv
        self.offset += T
        self.last_T = T
        self.keys[..., prev : self.offset, :] = k
        self.values[..., prev : self.offset, :] = v
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


class DeltaCache:
    """Gated DeltaNet layer state: the last (conv_kernel - 1) conv inputs and the delta-rule state [B, Hv, Dv, Dk].

    With ``track`` set, a multi-token pass also keeps its inputs (``hist``) so ``rewind`` can drop its last tokens
    (speculative decoding: rejected drafts). Only set it for short passes: it holds the pass's conv inputs.
    """

    def __init__(self):
        self.conv = None
        self.state = None
        self.offset = 0
        self.track = False
        self.hist = None
        self.hist_tok = None     # fused multi-token passes: (conv tail, state) before and after each token

    def rewind(self, keep: int):
        """Keep the first ``keep`` tokens of the last tracked pass: replay the recurrence from its start state (or
        take the kept token's saved state, after a fused multi-token pass)."""
        from mlx_lm.models.gated_delta import gated_delta_update

        if self.hist_tok is not None:
            T = len(self.hist_tok) - 1
            if keep < T:
                self.conv, self.state = self.hist_tok[keep]
                self.offset -= T - keep
            self.hist_tok = None
            return
        xin, s0, q, k, v, a_, b, A_log, dt_bias, K_ = self.hist
        T = q.shape[1]
        if keep >= T:
            return
        self.conv = mx.contiguous(xin[:, keep : keep + K_ - 1, :])
        if keep == 0:
            self.state = s0
        else:
            _, self.state = gated_delta_update(q[:, :keep], k[:, :keep], v[:, :keep], a_[:, :keep], b[:, :keep],
                                               A_log, dt_bias, s0)
        self.offset -= T - keep
        self.hist = None


class QSACache(KVCache):
    """KV cache of a Flash-Next indexed-attention layer plus the QSA indexer's key state: the raw indexer-key rows
    of the incomplete last block (``idx_tail`` [n, hd]) and the normed, RoPE'd mean-pooled key of every complete
    block (``idx_pooled`` [nb, hd]), both float32. Batch 1 only; no rewind (speculative decoding) yet."""

    def __init__(self):
        super().__init__()
        self.idx_tail = None
        self.idx_pooled = None
        self.track = False      # keep the last multi-token pass's key-state history (rewind, speculative decoding)
        self.qsa_hist = None


class PLEState:
    """Per-sequence state of a Flash-Next PLE layer: the last n-1 token ids (n-gram context; EOS before the
    sequence) and the last (kernel - 1) x dilation normed gated values (the causal conv's tail, zeros before)."""

    def __init__(self, n_ctx: int, eos: int, conv_tail: int, width: int):
        self.ctx = np.full(n_ctx, eos, dtype=np.int64)
        self.conv = mx.zeros((1, conv_tail, width), mx.float32)
        self.track = False
        self.hist = None


class SSDTier:
    """On-demand loader for SSD-tier experts with a simple byte-bounded LRU cache, plus background prefetch: the
    tensors of experts expected soon are read (os.pread, which releases the GIL) by a small thread pool, and a later
    miss on one of them takes the bytes already read instead of waiting for the SSD."""

    DTYPES = {"U32": np.uint32, "I32": np.int32, "F16": np.float16, "F32": np.float32, "U8": np.uint8,
              "U16": np.uint16, "I64": np.int64}
    MAX_PENDING = 128           # prefetched experts kept waiting for use (FIFO; ~3 MB each on Flash-Next)

    def __init__(self, path: Path, capacity_bytes: int, threads: int = 4):
        import os
        from concurrent.futures import ThreadPoolExecutor

        self.path = path
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        base = 8 + n
        self.fd = os.open(str(path), os.O_RDONLY)
        # tensors by expert ("L{layer}.E{e}.{proj}.{field}"): (field, dtype, shape, file offset, bytes)
        self.names: dict = {}
        for k, v in header.items():
            if k == "__metadata__":
                continue
            lay, ex, rest = k.split(".", 2)
            s, e = v["data_offsets"]
            self.names.setdefault(f"{lay}.{ex}.", []).append(
                (rest, self.DTYPES[v["dtype"]], tuple(v["shape"]), base + s, e - s))
        self.pool = ThreadPoolExecutor(threads)
        self.pending: OrderedDict = OrderedDict()
        self.capacity = capacity_bytes
        self.cache: OrderedDict = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.prefetched = 0       # reads started ahead of time
        self.prefetch_used = 0    # misses served from a prefetch
        self.load_s = 0.0

    def _read(self, pre: str) -> dict:
        import os

        return {rest: np.frombuffer(os.pread(self.fd, nb, off), dt).reshape(shape)
                for rest, dt, shape, off, nb in self.names.get(pre, [])}

    def prefetch(self, layer: int, experts):
        for e in experts:
            key = (layer, int(e))
            if key in self.cache or key in self.pending:
                continue
            self.pending[key] = self.pool.submit(self._read, f"L{layer}.E{int(e)}.")
            self.prefetched += 1
            while len(self.pending) > self.MAX_PENDING:
                self.pending.popitem(last=False)

    def get(self, layer: int, e: int, builder):
        key = (layer, e)
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key][0]
        self.misses += 1
        t0 = time.time()
        fut = self.pending.pop(key, None)
        if fut is not None:
            self.prefetch_used += 1
            arrs = fut.result()
        else:
            arrs = self._read(f"L{layer}.E{e}.")
        val = builder(arrs)
        nb = sum(a.nbytes for a in arrs.values())
        self.load_s += time.time() - t0
        self.cache[key] = (val, nb)
        self.bytes += nb
        while self.bytes > self.capacity and len(self.cache) > 1:
            _, (_, b) = self.cache.popitem(last=False)
            self.bytes -= b
        return val


# ----------------------------------------------------------------------------- model

class LBNLModel:
    # MLX keeps freed buffers for reuse; prefill temporaries have many different sizes, so without a limit the
    # free-buffer cache grew to ~7.6 GB on the 30B (process footprint 20.9 GB vs 14.2 GB with this limit).
    # None: 2 GB, or 0.5 GB in low-memory mode (on Qwen3.8-27B 0.5 GB costs ~7% prompt speed vs 2 GB, 2048
    # tokens: 59.3 vs 63.7 tok/s, and nothing in decode).
    CACHE_LIMIT_GB = None
    # Low-memory mode (default: below 32 GB of RAM) trades a little prompt speed for a smaller footprint:
    # 0.5 GB buffer cache, 512-token prompt chunks, and each prefill stage finished before the next is queued.

    @staticmethod
    def _ram_bytes() -> int:
        import os
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            return 64 * 2**30

    def __init__(self, model_dir: str | Path, ssd_cache_gb: float | None = None, low_memory: bool | None = None,
                 mtp: bool = False):
        self.low_memory = self._ram_bytes() < 32 * 2**30 if low_memory is None else bool(low_memory)
        lim = self.CACHE_LIMIT_GB if self.CACHE_LIMIT_GB is not None else (0.5 if self.low_memory else 2.0)
        mx.set_cache_limit(int(lim * 1e9))
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "littlebit_nl.json").read_text())
        self.config = json.loads((self.dir / "config.json").read_text())
        self.arch = get_arch(self.config)
        a = self.arch
        self.L = self.meta["trellis"]["L"]
        self.ob = self.meta["other"]
        W = {}
        for fn in self.meta["files"]["ram"]:
            W.update(mx.load(str(self.dir / fn)))
        self.W = W
        em, hm = self.meta.get("embed", self.ob), self.meta.get("lm_head", self.ob)
        self.embed = dict(w=W["model.embed_tokens.weight"], s=W["model.embed_tokens.scales"],
                          b=W["model.embed_tokens.biases"], gs=em["group_size"], bits=em["bits"])
        if "lm_head.weight" in W:
            self.lm_head = dict(w=W["lm_head.weight"], s=W["lm_head.scales"], b=W["lm_head.biases"],
                                gs=hm["group_size"], bits=hm["bits"])
        else:
            self.lm_head = self.embed
        # Flash-Next: hyper-connection residual streams (hc copies of the hidden state), no decoder RMSNorms; the
        # final hyper-connection mixer gives the lm_head input
        self.hc = int(getattr(a, "hc", 0) or 0)
        if self.hc:
            fn = a.final_names()
            self.final_hc = self._hc_weights({k: W[n] for k, n in fn.items()})
            self._ngram = None
            self._zero_d = mx.zeros((a.hidden,), mx.float32)
            self._hcf = None
        else:
            self.final_norm = W[a.final_norm_name]
            self.final_norm32 = self.final_norm.astype(mx.float32)
        self._eps = mx.array([a.rms_eps], dtype=mx.float32)
        self._log2base = mx.array([math.log2(a.rope_theta)], dtype=mx.float32)
        # optional affine token mixers (runtime/mixer_affine.py, lbmac add-mixer): used in place of coded ones
        from .mixer_affine import MIXER_FILE

        self.mix_aff = None
        if self.AFFINE_MIXER and (self.dir / MIXER_FILE).exists():
            arrs, md = mx.load(str(self.dir / MIXER_FILE), return_metadata=True)
            self.mix_aff = dict(W=arrs, bits=int(md["bits"]), gs=int(md["group_size"]))
        ssd_file = self.meta["files"].get("ssd")
        # ALL_RAM: read the SSD-tier experts into the RAM groups while the layers are built (_absorb_ssd)
        self._ssd_src = SSDTier(self.dir / ssd_file, 0, threads=1) if (ssd_file and self.ALL_RAM) else None
        self.layers =[self._build_layer(i, lm) for i, lm in enumerate(self.meta["layers"])]
        if self.HC_BITS == 8:            # the fp16 originals of the quantized hyper-connection weights
            for k in [k for k in W if k.endswith(("input_mix_weight_down.weight", "input_mix_weight_up.weight"))]:
                del W[k]
        self.ssd = None
        if self._ssd_src is not None:
            import os

            os.close(self._ssd_src.fd)
            self._ssd_src.pool.shutdown()
            self._ssd_src = None
        elif ssd_file:
            p = self.dir / ssd_file
            cap = (ssd_cache_gb * 1e9) if ssd_cache_gb is not None else 0.15 * p.stat().st_size
            self.ssd = SSDTier(p, int(max(cap, 64e6)))
        mx.eval([v for v in W.values()])
        # the dropped gate/up buffers sit in MLX's free-buffer cache (~11 GB on the 30B): hand them back to the OS
        mx.clear_cache()
        self._wire()
        self._slot0 = mx.array([0], dtype=mx.int32)
        self._slots01 = mx.array([0, 1], dtype=mx.int32)
        self._one = mx.array([1.0], dtype=mx.float32)
        self._hyb = self._hybrid_fusable()
        if self._hyb or (self.hc and any(l.get("kind") == "linear" for l in self.layers)):
            dk = a.lin_dk
            self._qs = mx.array(np.array([dk ** -1.0, dk ** -0.5, 1e-6 * dk ** -1.0], dtype=np.float32))
        # MTP head for speculative decoding (runtime/mtp.py, ~0.24 GB on Qwen3.8-27B): only loaded on request
        from .mtp import MTP_FILE, MTPHead

        mp = self.dir / MTP_FILE
        if mtp and not mp.exists():
            raise FileNotFoundError(f"{mp} not found (lbmac add-mtp)")
        if mtp:
            from .mtp import HCMTPHead

            self.mtp = HCMTPHead(self, mp) if self.hc else MTPHead(self, mp)
        else:
            self.mtp = None

    # Wire the weights (mx.set_wired_limit, as mlx-lm does for large models) so macOS can't compress or swap them.
    # Without it, fnext-B (46 GB on a 64 GB Mac) had up to 18 GB of its buffers in the memory compressor and every
    # GPU touch of them waited on decompression: a 2048-token prompt took 280 s instead of 48 s. None: wire when the
    # weights are over a third of RAM (limit: Metal's recommended working set); False: never; or a byte count.
    WIRED_LIMIT = None
    # Load the SSD-tier experts into RAM too (variant B models): every layer then takes the fused all-RAM paths.
    # Same output; needs the whole model's bytes in memory (fnext-B: 58.5 GB instead of 46.4 GB).
    ALL_RAM = False

    def _wire(self):
        lim = self.WIRED_LIMIT
        if lim is False or not hasattr(mx, "set_wired_limit"):
            return
        try:
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            cap = int(info["max_recommended_working_set_size"])
        except Exception:
            return
        if lim is None:
            if mx.get_active_memory() < self._ram_bytes() / 3:
                return
            lim = cap
        try:
            mx.set_wired_limit(min(int(lim), cap))
            self.wired = min(int(lim), cap)
        except Exception:
            pass

    # ------------------------------------------------------------------ loading
    def _build_layer(self, i: int, lm: dict) -> dict:
        a, W = self.arch, self.W
        p = a.layer_prefix(i)
        gs, bits = self.ob["group_size"], self.ob["bits"]
        lyr = dict(idx=i, moe=lm["moe"])
        if hasattr(a, "layer_types"):
            self._build_hybrid_mixer(lyr, i, lm)
        else:
            self._build_attention(lyr, i)
        if self.hc:
            self._build_hc_layer(lyr, i)
        else:
            lyr["in_norm"] = W[p + "input_layernorm.weight"]
            lyr["post_norm"] = W[p + "post_attention_layernorm.weight"]
            lyr["post_norm32"] = lyr["post_norm"].astype(mx.float32)
        self._build_mlp(lyr, i, lm)
        return lyr

    # ---- Flash-Next (qwen4_exp) extras: hyper-connections, PLE n-gram layer, QSA indexer
    def _hc_weights(self, w: dict, pre: str = "") -> dict:
        """Hyper-connection read/write weights. The group norm stays float32; the low-rank mix and the injection
        matmuls run in fp16 (1.26 GB for Flash-Next's 97 connections; float32 would double the bytes read per token)."""
        out = dict(norm=w[pre + "hc_norm.weight"].astype(mx.float32),
                   down=w[pre + "input_mix_weight_down.weight"].astype(mx.float16),
                   up=w[pre + "input_mix_weight_up.weight"].astype(mx.float16))
        if self.HC_BITS == 8:
            # MLX 8-bit affine, group 64 (8.5 b/w): -0.6 GB on Flash-Next and half the bytes each read streams
            for k in ("down", "up"):
                out[k] = tuple(mx.quantize(out[k], group_size=64, bits=8))
                mx.eval(*out[k])
        if pre + "block_inject_weight.weight" in w:
            out["inject"] = w[pre + "block_inject_weight.weight"].astype(mx.float16)
        return out

    def _build_hc_layer(self, lyr: dict, i: int):
        a, W = self.arch, self.W
        p = a.layer_prefix(i)
        lyr["hc_attn"] = self._hc_weights(W, p + "attn_hyper_connection.")
        lyr["hc_mlp"] = self._hc_weights(W, p + "mlp_hyper_connection.")
        lb = lyr["mix_in"]["kind"] == "lb" and lyr["mix_out"]["kind"] == "lb"
        lyr["mix_fused"] = bool(lb and not any(g["r"] for g in lyr["mix_in"]["groups"] + lyr["mix_out"]["groups"])
                                and (not a.is_linear(i)
                                     or K.dn_fusable(a.lin_nk, a.lin_nv, a.lin_dk, a.lin_dv, a.conv_kernel)))
        if not a.is_linear(i) and a.idx_heads:
            q = p + "self_attn.indexer."
            lyr["idx_qk"] = W[q + "index_qk_proj.weight"].astype(mx.float16)
            lyr["idx_qnorm"] = W[q + "q_layernorm.weight"].astype(mx.float32)
            lyr["idx_knorm"] = W[q + "k_layernorm.weight"].astype(mx.float32)
        if i in a.ple_layers:
            q = p + "ple."
            e = q + "ple_embedding."
            # the PLE projections are small (one layer): float32, so the n-gram path matches the reference closely
            lyr["ple"] = dict(
                key=W[q + "key_proj.weight"].astype(mx.float32), value=W[q + "value_proj.weight"].astype(mx.float32),
                norm_key=W[q + "norm_key.weight"].astype(mx.float32),
                norm_query=W[q + "norm_query.weight"].astype(mx.float32),
                norm_conv=W[q + "norm_conv.weight"].astype(mx.float32),
                conv_w=W[q + "conv1d.weight"].reshape(a.stream_dim, a.ple_conv_kernel).astype(mx.float32),
                mult=np.array(W[e + "layer_multipliers"]).astype(np.int64),
                sizes=np.array(W[e + "ngram_heads_vocab_sizes"]).astype(np.int64),
                offsets=np.array(W[e + "ngram_heads_offsets"]).astype(np.int64))

    def _affine(self, name: str) -> dict:
        W, o = self.W, self.ob
        base = name[: -len(".weight")]
        return dict(w=W[base + ".weight"], s=W[base + ".scales"], b=W[base + ".biases"], gs=o["group_size"],
                    bits=o["bits"])

    def _fuse_affine(self, names: list[str]) -> dict:
        """Several 8-bit affine linears with the same input -> one matmul (rows concatenated); originals dropped."""
        parts = [self._affine(n) for n in names]
        out = dict(gs=parts[0]["gs"], bits=parts[0]["bits"],
                   **{t: mx.concatenate([q[t] for q in parts]) for t in ("w", "s", "b")})
        mx.eval(out["w"], out["s"], out["b"])
        for n in names:
            base = n[: -len(".weight")]
            for t in (".weight", ".scales", ".biases"):
                self.W.pop(base + t, None)
        return out

    # use runtime/mixer_affine.py's affine token mixers when the model directory has them
    AFFINE_MIXER = True

    @staticmethod
    def _kmax(g: dict) -> int:
        if "kmax" not in g:
            g["kmax"] = int(np.array(g["kbits"]).max())
        return g["kmax"]

    def _mixer_stage(self, specs: dict, names: list[str], coded: dict) -> dict:
        """One token-mixer stage (projections sharing an input): LittleBit-NL groups ("lb", one shared input
        rotation) or one fused affine matmul ("aff": the 8-bit "other" tensors, or the mixer_affine add-on, whose
        coded originals are then dropped before they're ever loaded)."""
        bases = [specs[n].name[: -len(".weight")] for n in names]
        if self.mix_aff is not None and all(b + ".weight" in self.mix_aff["W"] for b in bases):
            A = self.mix_aff["W"]
            for b in bases:
                for t in ("codes", "code_off", "kbits", "scale", "sig_in", "sig_out", "sU", "sV", "u1", "mid", "v2"):
                    self.W.pop(f"{b}.{t}", None)
            q = dict(gs=self.mix_aff["gs"], bits=self.mix_aff["bits"],
                     **{t: mx.concatenate([A[b + suf] for b in bases]) if len(bases) > 1 else A[bases[0] + suf]
                        for t, suf in (("w", ".weight"), ("s", ".scales"), ("b", ".biases"))})
            mx.eval(q["w"], q["s"], q["b"])
            for b in bases:
                for suf in (".weight", ".scales", ".biases"):
                    A.pop(b + suf, None)
            return dict(kind="aff", q=q, sizes=[specs[n].out_features for n in names])
        if all(n in coded for n in names):
            return dict(kind="lb", groups=[self._group(specs[n].name[: -len(".weight")] + ".", coded[n])
                                           for n in names])
        assert not any(n in coded for n in names), names
        return dict(kind="aff", q=self._fuse_affine([specs[n].name for n in names]),
                    sizes=[specs[n].out_features for n in names])

    def _proj(self, st: dict, x):
        """x [B, T, n] -> [B, T, m_j] for each projection of a mixer stage."""
        B, T, n = x.shape
        if st["kind"] == "aff":
            y = qmm(x, st["q"])
            outs, o = [], 0
            for m in st["sizes"]:
                outs.append(y[..., o : o + m])
                o += m
            return outs
        N = B * T
        xr = K.hadamard(x.reshape(N, n), pre=st["groups"][0]["sig_in"])
        outs = []
        for g in st["groups"]:
            if self.MULTI_TOKEN_MV and N == 3 and K.mvt_supported(g, 2) and self._kmax(g) >= 4:
                # 3 inputs at 4-5 bits spill registers (Flash-Next qkv 10240 x 2560 at k=5: 303 us vs 91 for one
                # token): 2 + 1 instead (124 + 91 us)
                y = mx.concatenate([K.lbnl_matvec_tokens(xr[:2], g, self._slot0, self.L)[0],
                                    K.lbnl_matvec(xr[2:], g, self._slot0, 1, self.L)])
            elif self.MULTI_TOKEN_MV and K.mvt_supported(g, N):
                y = K.lbnl_matvec_tokens(xr, g, self._slot0, self.L)[0]
            elif N <= self.FEW_TOKENS or not K.mm_supported(g["m"], g["n"]):
                y = K.lbnl_matvec(xr, g, mx.zeros((N,), mx.int32), N, self.L)
            elif self.DEQ_MM_TOKENS and N >= self.DEQ_MM_TOKENS:
                y = self._deq_mm(xr, g, self._slot0)[0]
            else:
                z = mx.array([0], dtype=mx.int32)
                y = K.lbnl_mm(xr, g, z, z, mx.array([N], dtype=mx.int32), N, L=self.L)[0]
            outs.append(K.hadamard(y, post=g["sig_out"], transpose=True).reshape(B, T, g["m"]))
        return outs

    # Multi-token passes of at least this many tokens through a dense (single-slot) coded group decode its weights
    # once to fp16 and run an MLX matmul: lbnl_mm decodes every 64-row block again for each 32 tokens (64 times
    # for a 2048-token chunk). Used for the token-mixer projections and Flash-Next's shared expert. 0 = off.
    DEQ_MM_TOKENS = 128

    def _deq_mm(self, xr, g: dict, slots: mx.array):
        """xr [N, n] float32 -> [len(slots), N, m] float32 = x @ (scale*C_slot)^T, weights decoded once (fp16, exact
        in float32 as lbnl_mm uses them)."""
        W = K.lbnl_dequant(g, slots, self.L).astype(mx.float32)          # [k, m, n]
        return xr[None] @ W.transpose(0, 2, 1)

    def _build_hybrid_mixer(self, lyr: dict, i: int, lm: dict):
        """Qwen3.5: Gated DeltaNet (kind "linear") or gated full attention (kind "full") token mixer."""
        a, W = self.arch, self.W
        specs = {s.proj: s for s in a.attn_specs(i)}
        coded = lm.get("mixer", {})
        p = a.layer_prefix(i)
        if a.is_linear(i):
            lyr["kind"] = "linear"
            q = p + "linear_attn."
            lyr["mix_in"] = self._mixer_stage(specs, ["qkv", "z"], coded)      # in_proj_qkv | in_proj_z
            lyr["mix_out"] = self._mixer_stage(specs, ["out"], coded)
            lyr["ba"] = mx.concatenate([W[q + "in_proj_b.weight"], W[q + "in_proj_a.weight"]]).astype(mx.float16)
            lyr["A_log"] = W[q + "A_log"].astype(mx.float32)
            lyr["dt_bias"] = W[q + "dt_bias"].astype(mx.float32)
            lyr["conv_w"] = W[q + "conv1d.weight"].reshape(a.conv_dim, a.conv_kernel).astype(mx.float32)
            lyr["gnorm"] = W[q + "norm.weight"].astype(mx.float32)
        else:
            lyr["kind"] = "full"
            lyr["mix_in"] = self._mixer_stage(specs, ["q", "k", "v"], coded)  # (q | gate) per head, k, v
            lyr["mix_out"] = self._mixer_stage(specs, ["o"], coded)
            lyr["q_norm"] = W[p + "self_attn.q_norm.weight"]
            lyr["k_norm"] = W[p + "self_attn.k_norm.weight"]

    def _build_attention(self, lyr: dict, i: int):
        a, W = self.arch, self.W
        p = a.layer_prefix(i)
        gs, bits = self.ob["group_size"], self.ob["bits"]
        for s in a.attn_specs(i):
            base = s.name[: -len(".weight")]
            lyr[s.proj] = dict(w=W[base + ".weight"], s=W[base + ".scales"], b=W[base + ".biases"], gs=gs, bits=bits)
        if not a.attention_bias and all(x in lyr for x in ("q", "k", "v")):
            # one fused q|k|v matmul instead of three (decode is dispatch-bound); originals are dropped
            parts = [lyr.pop(x) for x in ("q", "k", "v")]
            lyr["qkv"] = dict(gs=gs, bits=bits, **{t: mx.concatenate([q[t] for q in parts]) for t in ("w", "s", "b")})
            mx.eval(lyr["qkv"]["w"], lyr["qkv"]["s"], lyr["qkv"]["b"])
            for s in a.attn_specs(i):
                if s.proj in ("q", "k", "v"):
                    base = s.name[: -len(".weight")]
                    for t in (".weight", ".scales", ".biases"):
                        W.pop(base + t, None)
        if a.has_qk_norm:
            lyr["q_norm"] = W[p + "self_attn.q_norm.weight"]
            lyr["k_norm"] = W[p + "self_attn.k_norm.weight"]
        if a.attention_bias:
            for x in ("q", "k", "v"):
                lyr[x + "_bias"] = W[p + f"self_attn.{x}_proj.bias"]

    def _build_mlp(self, lyr: dict, i: int, lm: dict):
        a, W = self.arch, self.W
        p = a.layer_prefix(i)
        mp = p + ("mlp.experts." if lm["moe"] else "mlp.")
        if lm["moe"]:
            lyr["router"] = W[a.router_spec(i).name]
        slot = np.array(lm["slot"], dtype=np.int32)
        g = {proj: self._group(mp + proj + ".", lm["proj"][proj]) for proj in ("gate", "up", "down")}
        if self._ssd_src is not None and (slot < 0).any():
            slot = self._absorb_ssd(i, slot, g, mp)
        lyr["slot_np"] = slot
        lyr["slot"] = mx.array(np.maximum(slot, 0))
        lyr["ram_mask"] = mx.array(slot >= 0)
        lyr["n_ram"] = int((slot >= 0).sum())
        lyr["has_ssd"] = bool((slot < 0).any())
        lyr["E"] = lm["num_experts"]
        lyr["sig_gu"] = g["gate"]["sig_in"]
        lyr["tau_g"] = g["gate"]["sig_out"]
        lyr["tau_u"] = g["up"]["sig_out"]
        lyr["sig_d"] = g["down"]["sig_in"]
        lyr["tau_d"] = g["down"]["sig_out"]
        lyr["GU"] = self._concat_groups(g["gate"], g["up"])
        lyr["D"] = g["down"]
        lyr["f"] = g["gate"]["m"]
        lyr["fused"] = bool(lm["moe"] and not lyr["has_ssd"] and K.moe_fusable(a.hidden, lyr["f"], lyr["E"], a.top_k))
        if lm["moe"] and self.hc:
            # Flash-Next: fp16 router weights with float32 logits (fp32 inputs and accumulation), as the compressor and
            # the reference compute them; fp16-rounded logits tie often among 512 experts, and a tie broken differently
            # flips an expert. route() and the fused hc_moe_pre kernel both do this.
            lyr["router"] = lyr["router"].astype(mx.float16)
            lyr["slot_raw"] = mx.array(slot)
            lyr["hc_fused"] = K.hc_moe_fusable(a.hidden, lyr["f"], lyr["E"], a.top_k)
        elif lm["moe"] and lyr["router"].dtype != mx.float16:
            lyr["router"] = lyr["router"].astype(mx.float16)
        # Materialise the fused gate+up copy now and drop the separate gate/up arrays, so only one copy stays
        # in memory (keeping both cost 7.2 GB extra on Qwen3-30B-A3B: 21.4 GB peak for a 12.9 GB model).
        mx.eval([v for v in lyr["GU"].values() if isinstance(v, mx.array)])
        for proj in ("gate", "up"):
            pre = mp + proj + "."
            for key in [k for k in W if k.startswith(pre)]:
                del W[key]

    def _absorb_ssd(self, i: int, slot: np.ndarray, g: dict, mp: str) -> np.ndarray:
        """ALL_RAM: append layer i's SSD-tier experts to its RAM groups (codes, offsets, rates, scales, low-rank
        parts) and give them RAM slots after the existing ones. The packed bits are the same, so the model's output
        doesn't change; only where the experts live (and the decode path: fused, no host sync, no SSD reads)."""
        cold = np.flatnonzero(slot < 0)
        slot = slot.copy()
        slot[cold] = int((slot >= 0).sum()) + np.arange(len(cold), dtype=np.int32)
        reads = [self._ssd_src._read(f"L{i}.E{int(e)}.") for e in cold]
        for proj, grp in g.items():
            codes = [r[proj + ".codes"].reshape(-1) for r in reads]
            sizes = np.array([c.size for c in codes], dtype=np.int64)
            off = int(grp["codes"].shape[0]) + np.concatenate([[0], np.cumsum(sizes[:-1])])
            if off[-1] + sizes[-1] >= 2**32:
                raise ValueError(f"layer {i} {proj}: codes too long for uint32 offsets")
            kb = np.concatenate([r[proj + ".kbits"].reshape(-1) for r in reads]).astype(np.uint32)
            new = dict(codes=mx.concatenate([grp["codes"], mx.array(np.concatenate(codes))]),
                       code_off=mx.concatenate([grp["code_off"], mx.array(off.astype(np.uint32))]),
                       kbits=mx.concatenate([grp["kbits"], mx.array(kb)]),
                       scale=mx.concatenate([grp["scale"], mx.array(np.stack([r[proj + ".scale"] for r in reads]))]))
            if grp["r"] > 0:
                for k in ("sU", "sV", "u1", "mid", "v2"):
                    new[k] = mx.concatenate([grp[k], mx.array(np.stack([r[proj + "." + k] for r in reads]))])
            mx.eval(list(new.values()))
            grp.update(new)
            for k, v in new.items():          # replace the RAM-only arrays, so they are freed
                self.W[mp + proj + "." + k] = v
        return slot

    def _group(self, q: str, pm: dict) -> dict:
        W = self.W
        grp = dict(m=pm["m"], n=pm["n"], r=pm["rank"], codes=W[q + "codes"], code_off=W[q + "code_off"],
                   kbits=W[q + "kbits"], scale=W[q + "scale"], sig_in=W[q + "sig_in"], sig_out=W[q + "sig_out"])
        if pm["rank"] > 0:
            for k in ("sU", "sV", "u1", "mid", "v2"):
                grp[k] = W[q + k]
        return grp

    @staticmethod
    def _concat_groups(g1: dict, g2: dict) -> dict:
        n1 = g1["codes"].shape[0]
        out = dict(m=g1["m"], n=g1["n"], r=g1["r"])
        out["codes"] = mx.concatenate([g1["codes"], g2["codes"]])
        out["code_off"] = mx.concatenate([g1["code_off"], g2["code_off"] + n1])
        out["kbits"] = mx.concatenate([g1["kbits"], g2["kbits"]])
        out["scale"] = mx.concatenate([g1["scale"], g2["scale"]])
        if g1["r"] > 0:
            for k in ("sU", "sV", "u1", "mid", "v2"):
                out[k] = mx.concatenate([g1[k], g2[k]])
        out["S"] = g1["scale"].shape[0]
        return out

    def _ssd_expert(self, lyr: dict, e: int) -> dict:
        """Single-expert GU/D groups for an SSD-tier expert (cached)."""
        lm = self.meta["layers"][lyr["idx"]]["proj"]

        def build(arrs):
            def grp(proj):
                pm = lm[proj]
                codes = arrs[proj + ".codes"].reshape(-1)
                g = dict(m=pm["m"], n=pm["n"], r=pm["rank"], codes=mx.array(codes),
                         code_off=mx.array(np.zeros(1, np.uint32)), kbits=mx.array(arrs[proj + ".kbits"]),
                         scale=mx.array(arrs[proj + ".scale"][None]))
                if pm["rank"] > 0:
                    for k in ("sU", "sV", "u1", "mid", "v2"):
                        g[k] = mx.array(arrs[proj + "." + k][None])
                return g

            gg, gu, gd = grp("gate"), grp("up"), grp("down")
            GU = self._concat_groups(gg, gu)
            mx.eval([v for v in list(GU.values()) + list(gd.values()) if isinstance(v, mx.array)])
            return dict(GU=GU, D=gd)

        return self.ssd.get(lyr["idx"], e, build)

    # ------------------------------------------------------------------ blocks
    def deltanet(self, lyr, x, cache: DeltaCache):
        """Gated DeltaNet token mixer. x [B, T, d] fp16 (normed) -> [B, T, d] fp16."""
        from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

        a = self.arch
        B, T, _ = x.shape
        nk, nv, dk, dv, K_, C = a.lin_nk, a.lin_nv, a.lin_dk, a.lin_dv, a.conv_kernel, a.conv_dim
        qkv, z = self._proj(lyr["mix_in"], x)
        qkv, z = qkv.astype(mx.float32), z.astype(mx.float32)
        ba = (x @ lyr["ba"].T).astype(mx.float32)
        b, a_ = ba[..., :nv], ba[..., nv:]
        prev = cache.conv if cache.conv is not None else mx.zeros((B, K_ - 1, C), mx.float32)
        xin = mx.concatenate([prev, qkv], axis=1)                     # [B, K-1+T, C]
        # a copy: a plain slice is a view that keeps all of xin alive (21 MB per DeltaNet layer per 512 prompt
        # tokens on Qwen3.8-27B, 1.2 GB over 48 layers until the first decode step)
        cache.conv = mx.contiguous(xin[:, -(K_ - 1):, :])
        w = lyr["conv_w"]
        conv = xin[:, 0:T, :] * w[:, 0]
        for j in range(1, K_):
            conv = conv + xin[:, j : j + T, :] * w[:, j]
        conv = conv * mx.sigmoid(conv)
        q = conv[..., : a.key_dim].reshape(B, T, nk, dk)
        k = conv[..., a.key_dim : 2 * a.key_dim].reshape(B, T, nk, dk)
        v = conv[..., 2 * a.key_dim :].reshape(B, T, nv, dv)
        q, k = normalize_qk(q, k, inv_scale=dk ** -0.5, eps=1e-6)
        if cache.track and T > 1:
            cache.hist = (xin, cache.state, q, k, v, a_, b, lyr["A_log"], lyr["dt_bias"], K_)
            cache.hist_tok = None
        o, cache.state = gated_delta_update(q, k, v, a_, b, lyr["A_log"], lyr["dt_bias"], cache.state)
        cache.offset += T
        gate = mx.sigmoid(z) if a.gate_act == "sigmoid" else z * mx.sigmoid(z)    # Flash-Next: sigmoid
        o = mx.fast.rms_norm(o, lyr["gnorm"], a.rms_eps) * gate.reshape(B, T, nv, dv)
        return self._proj(lyr["mix_out"], o.reshape(B, T, a.value_dim).astype(mx.float16))[0]

    def gated_attention(self, lyr, x, cache: KVCache):
        """Qwen3.5 full attention: q_proj gives (q, gate) per head, RoPE on the first rotary_dim dims, sigmoid gate.
        Flash-Next adds the QSA indexer: past budget + ratio - 1 keys, each query attends to its top blocks only."""
        B, T, _ = x.shape
        mask = self._qsa_mask(lyr, x, cache) if "idx_qk" in lyr else None
        o = self._gated_attention_core(lyr, *self._proj(lyr["mix_in"], x), cache, B, T, mask=mask)
        return self._proj(lyr["mix_out"], o)[0]

    def _rope_at(self, x, pos):
        """Partial RoPE (rotate-half layout, first rotary_dim dims) at explicit positions: pos broadcasts against
        x.shape[:-1]."""
        a = self.arch
        rd = a.rotary_dim
        inv = 1.0 / (mx.array(a.rope_theta, dtype=mx.float32) ** (mx.arange(0, rd, 2, dtype=mx.float32) / rd))
        ang = pos.astype(mx.float32)[..., None] * inv
        c, s = mx.cos(ang), mx.sin(ang)
        x1, x2 = x[..., : rd // 2], x[..., rd // 2 : rd]
        return mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s, x[..., rd:]], axis=-1)

    # False: Flash-Next attention layers attend to every past token (diagnostic; the model was trained with QSA)
    QSA = True

    def _qsa_keys(self, lyr, cache: QSACache, kraw, off: int):
        """Append T raw indexer-key rows (positions off..off+T-1) to the QSA key state: complete blocks are pooled,
        normed and RoPE'd at their start position; the rest stays as the raw tail."""
        a = self.arch
        r, hd = a.idx_ratio, a.idx_dim
        T = kraw.shape[0]
        tail = kraw if cache.idx_tail is None else mx.concatenate([cache.idx_tail, kraw])
        start = off + T - tail.shape[0]                                            # position of tail[0]
        nfull = tail.shape[0] // r
        if nfull:
            blocks = mx.fast.rms_norm(tail[: nfull * r].reshape(nfull, r, hd).mean(1), lyr["idx_knorm"], a.rms_eps)
            blocks = self._rope_at(blocks, start + r * mx.arange(nfull))
            cache.idx_pooled = blocks if cache.idx_pooled is None else mx.concatenate([cache.idx_pooled, blocks])
        cache.idx_tail = mx.contiguous(tail[nfull * r :])

    def _qsa_mask(self, lyr, x, cache: QSACache):
        """Flash-Next QSA indexer (arch.Qwen4ExpArch.qsa_mask with a cache). Updates the indexer key state for the
        T new tokens and returns None while every query still sees at most budget / ratio complete blocks (then
        it selects them all: plain causal attention), else the bool mask [1, 1, T, offset + T]: per query, the top
        budget / ratio complete blocks by indexer score plus the incomplete tail. Batch 1."""
        a = self.arch
        B, T, _ = x.shape
        assert B == 1, "QSA indexer: batch 1 only"
        r, hd, nh = a.idx_ratio, a.idx_dim, a.idx_heads
        off = cache.offset
        qk = (x.astype(mx.float16) @ lyr["idx_qk"].T).astype(mx.float32)[0]          # [T, (nh + 1) hd]
        kraw = qk[:, nh * hd :]
        if cache.track and T > 1:
            cache.qsa_hist = (cache.idx_tail, cache.idx_pooled, kraw, off)
        self._qsa_keys(lyr, cache, kraw, off)
        Tk = off + T
        K = a.idx_budget // r
        if Tk // r <= K or not self.QSA:
            return None
        pooled = cache.idx_pooled
        nb = pooled.shape[0]
        tpos = off + mx.arange(T)
        q = mx.fast.rms_norm(qk[:, : nh * hd].reshape(T, nh, hd), lyr["idx_qnorm"], a.rms_eps)
        q = self._rope_at(q, tpos[:, None])
        scores = mx.maximum((q.reshape(T * nh, hd) @ pooled.T).reshape(T, nh, nb), 0).sum(1) / math.sqrt(hd)
        nbq = (tpos + 1) // r                                                      # complete blocks query t sees
        valid = mx.arange(nb)[None, :] < nbq[:, None]
        scores = mx.where(valid, scores, -mx.inf)
        top = mx.argpartition(-scores, kth=K - 1, axis=-1)[:, :K]
        sel = mx.put_along_axis(mx.zeros((T, nb), mx.bool_), top, mx.array(True), axis=-1) & valid
        j = mx.arange(Tk)
        blk = mx.take(sel, mx.minimum(j // r, nb - 1), axis=1)                     # [T, Tk]
        in_blocks = j[None, :] < (nbq * r)[:, None]
        tail_ok = (~in_blocks) & (j[None, :] <= tpos[:, None])
        return mx.where(in_blocks, blk, tail_ok)[None, None]

    def _gated_attention_core(self, lyr, qg, k, v, cache: KVCache, B: int, T: int, mask=None):
        """Projections (q|gate, k, v) -> gated attention output before o_proj, fp16 [B, T, H*hd]. mask: optional
        bool [1, 1, T, offset + T] (True = attend; includes causality) instead of plain causal."""
        a = self.arch
        H, KV, hd = a.n_heads, a.n_kv, a.head_dim
        qg = qg.reshape(B, T, H, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(B, T, H * hd).astype(mx.float32)
        k = k.reshape(B, T, KV, hd)
        v = v.reshape(B, T, KV, hd)
        q = mx.fast.rms_norm(q, lyr["q_norm"], a.rms_eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k, lyr["k_norm"], a.rms_eps).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        off = cache.offset
        q = mx.fast.rope(q, a.rotary_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=off)
        k = mx.fast.rope(k, a.rotary_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=off)
        k, v = cache.update(k.astype(mx.float16), v.astype(mx.float16))
        if mask is None:
            mask = "causal" if T > 1 else None
        o = mx.fast.scaled_dot_product_attention(q.astype(mx.float16), k, v, scale=hd ** -0.5, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(B, T, H * hd).astype(mx.float32) * mx.sigmoid(gate)
        return o.astype(mx.float16)

    # ---- batch-1 decode of Qwen3.5 hybrid layers through the fused kernels (see kernels.py, "fused hybrid decode")
    def _hybrid_fusable(self) -> bool:
        a = self.arch
        if not hasattr(a, "layer_types"):
            return False
        for lyr in self.layers:
            if (lyr["mix_in"]["kind"] != "lb" or lyr["mix_out"]["kind"] != "lb" or lyr["moe"] or lyr["has_ssd"]
                    or lyr["GU"]["r"] or lyr["D"]["r"] or any(g["r"] for g in lyr["mix_in"]["groups"])
                    or lyr["mix_out"]["groups"][0]["r"]):
                return False
        if not K.rnr_fusable(a.hidden):
            return False
        if any(l.get("kind") == "linear" for l in self.layers):
            return K.dn_fusable(a.lin_nk, a.lin_nv, a.lin_dk, a.lin_dv, a.conv_kernel)
        return True

    def _mv(self, x, grp):
        return K.lbnl_matvec(x, grp, self._slot0, 1, self.L)

    def _deltanet_fused(self, lyr, xr, hn16, cache: DeltaCache):
        """xr: rotated normed input [1, d], hn16 its fp16 unrotated form -> out_proj output, still rotated [1, d]."""
        from mlx_lm.models.gated_delta import gated_delta_kernel

        a = self.arch
        nk, nv, dk, dv = a.lin_nk, a.lin_nv, a.lin_dk, a.lin_dv
        g_qkv, g_z = lyr["mix_in"]["groups"]
        g_out = lyr["mix_out"]["groups"][0]
        if cache.conv is None:
            cache.conv = mx.zeros((1, a.conv_kernel - 1, a.conv_dim), mx.float32)
        if cache.state is None:
            cache.state = mx.zeros((1, nv, dv, dk), mx.float32)
        ba = hn16 @ lyr["ba"].T
        q, k, v, cache.conv, g, beta = K.dn_pre(K.had_blocks(self._mv(xr, g_qkv)), g_qkv["sig_out"], cache.conv,
                                                 lyr["conv_w"], ba, lyr["A_log"], lyr["dt_bias"], self._qs,
                                                 nk, nv, dk, dv)
        o, cache.state = gated_delta_kernel(q.reshape(1, 1, nk, dk), k.reshape(1, 1, nk, dk), v.reshape(1, 1, nv, dv),
                                            g.reshape(1, 1, nv), beta.reshape(1, 1, nv), cache.state)
        cache.offset += 1
        xo = K.dn_post(o, self._mv(xr, g_z), g_z["sig_out"], lyr["gnorm"], g_out["sig_in"], self._eps, dv,
                       sigmoid_gate=a.gate_act == "sigmoid")
        return self._mv(xo, g_out)

    def _gated_attention_fused(self, lyr, xr, cache: KVCache):
        outs = [K.hadamard(self._mv(xr, g), post=g["sig_out"], transpose=True).reshape(1, 1, g["m"])
                for g in lyr["mix_in"]["groups"]]
        o = self._gated_attention_core(lyr, *outs, cache, 1, 1)
        g_out = lyr["mix_out"]["groups"][0]
        return self._mv(K.hadamard(o.reshape(1, -1), pre=g_out["sig_in"]), g_out)

    def _hybrid_decode(self, ids: mx.array, caches: list) -> mx.array:
        """One token through all layers: ~15 dispatches per DeltaNet layer. Each branch's output rotation is applied
        by the next res_norm_rot together with the residual add, the RMSNorm and the next branch's input rotation."""
        a = self.arch
        h = self.embed_tokens(ids).reshape(a.hidden)
        y, tau = None, None
        for lyr, cache in zip(self.layers, caches):
            h, xr, hn16 = K.res_norm_rot(h, y, tau, lyr["in_norm"], lyr["mix_in"]["groups"][0]["sig_in"], self._eps,
                                         norm16=True)
            if lyr["kind"] == "linear":
                y = self._deltanet_fused(lyr, xr, hn16, cache)
            else:
                y = self._gated_attention_fused(lyr, xr, cache)
            h, xr, _ = K.res_norm_rot(h, y, lyr["mix_out"]["groups"][0]["sig_out"], lyr["post_norm32"], lyr["sig_gu"],
                                      self._eps, norm16=False)
            ar = K.moe_mid(K.lbnl_matvec(xr, lyr["GU"], self._slots01, 1, self.L), lyr["tau_g"], lyr["tau_u"],
                           lyr["sig_d"], 1)
            y, tau = self._mv(ar, lyr["D"]), lyr["tau_d"]
        h, _ = K.moe_post(y, self._one, tau, h)
        return mx.fast.rms_norm(h.reshape(1, 1, a.hidden), self.final_norm32, a.rms_eps)

    def attention(self, lyr, x, cache: KVCache, pos: mx.array | None = None):
        """pos: int32 [1] current position, given for batch-1 decode -> fused q/k norm + RoPE kernel."""
        kind = lyr.get("kind")
        if kind == "linear":
            return self.deltanet(lyr, x, cache)
        if kind == "full":
            return self.gated_attention(lyr, x, cache)
        a = self.arch
        B, T, _ = x.shape
        if pos is not None and "qkv" in lyr and a.has_qk_norm and K.att_fusable(a.head_dim):
            q, k, v = K.att_pre(qmm(x, lyr["qkv"]), lyr["q_norm"], lyr["k_norm"], self._eps, pos, self._log2base,
                                a.n_heads, a.n_kv, a.head_dim)
            k, v = cache.update(k, v)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.head_dim ** -0.5)
            # (1, H, 1, D) is laid out like (1, 1, H*D) when T == 1: no transpose copy
            return qmm(o.reshape(B, T, a.n_heads * a.head_dim), lyr["o"])
        if "qkv" in lyr:
            qkv = qmm(x, lyr["qkv"])
            nq, nk = a.n_heads * a.head_dim, a.n_kv * a.head_dim
            q, k, v = qkv[..., :nq], qkv[..., nq : nq + nk], qkv[..., nq + nk :]
        else:
            q, k, v = qmm(x, lyr["q"]), qmm(x, lyr["k"]), qmm(x, lyr["v"])
        if a.attention_bias:
            q, k, v = q + lyr["q_bias"], k + lyr["k_bias"], v + lyr["v_bias"]
        q = q.reshape(B, T, a.n_heads, a.head_dim)
        k = k.reshape(B, T, a.n_kv, a.head_dim)
        v = v.reshape(B, T, a.n_kv, a.head_dim)
        if a.has_qk_norm:
            q = mx.fast.rms_norm(q, lyr["q_norm"], a.rms_eps)
            k = mx.fast.rms_norm(k, lyr["k_norm"], a.rms_eps)
        q, k, v = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
        off = cache.offset
        q = mx.fast.rope(q, a.head_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=off)
        k = mx.fast.rope(k, a.head_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=off)
        k, v = cache.update(k.astype(mx.float16), v.astype(mx.float16))
        o = mx.fast.scaled_dot_product_attention(q.astype(mx.float16), k, v, scale=a.head_dim ** -0.5,
                                                 mask="causal" if T > 1 else None)
        o = o.transpose(0, 2, 1, 3).reshape(B, T, a.n_heads * a.head_dim)
        return qmm(o, lyr["o"])

    # Flash-Next speed option: route among the RAM-tier experts only (the SSD tier, the coldest experts, is never
    # picked: no host round trip per layer, no SSD reads). It changes the model: measure its quality first.
    RAM_ONLY = False

    def _ssd_live(self, lyr) -> bool:
        return lyr["has_ssd"] and not (self.RAM_ONLY and self.hc)

    def route(self, lyr, xn):
        if self.hc:
            logits = xn.astype(mx.float32) @ lyr["router"].astype(mx.float32).T
            if self.RAM_ONLY and lyr["has_ssd"]:
                E = self.arch.n_routed
                logits = mx.concatenate([mx.where(lyr["ram_mask"][:E], logits[..., :E], -mx.inf), logits[..., E:]], -1)
        else:
            logits = (xn.astype(mx.float16) @ lyr["router"].T).astype(mx.float32)
        k = self.arch.top_k
        E = getattr(self.arch, "n_routed", None)
        if E is not None and logits.shape[-1] == E + 1:
            # Flash-Next: softmax top-k over the routed experts (renormalised), plus the shared expert (coded as
            # expert E) always, weighted by its sigmoid gate (the router's last row)
            lr = logits[..., :E]
            idx = mx.argpartition(-lr, kth=k - 1, axis=-1)[..., :k]
            w = mx.take_along_axis(mx.softmax(lr, axis=-1), idx, axis=-1)
            if self.arch.norm_topk_prob:
                w = w / w.sum(-1, keepdims=True)
            idx = mx.concatenate([idx.astype(mx.int32), mx.full(idx.shape[:-1] + (1,), E, mx.int32)], axis=-1)
            w = mx.concatenate([w, mx.sigmoid(logits[..., E:])], axis=-1)
            return idx, w
        idx = mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k]
        sel = mx.take_along_axis(logits, idx, axis=-1)
        probs = mx.softmax(logits, axis=-1)
        w = mx.take_along_axis(probs, idx, axis=-1)
        if self.arch.norm_topk_prob:
            w = w / w.sum(-1, keepdims=True)
        return idx.astype(mx.int32), w

    def _mlp_vec(self, lyr, xr, GU, D, gu_slots, d_slots, k):
        """Rotated input xr [1, d] -> rotated down outputs [k, d] for k gathered experts."""
        L = self.L
        y_gu = K.lbnl_matvec(xr, GU, gu_slots, 1, L)  # [2k, f]
        ar = K.moe_mid(y_gu, lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], k)   # H(sig_d * SiLU(g) * u)
        return K.lbnl_matvec(ar, D, d_slots, k, L)  # [k, d]

    def mlp_decode(self, lyr, xn):
        """xn [1, d] float32 -> [1, d]."""
        xr = K.hadamard(xn, pre=lyr["sig_gu"])
        if not lyr["moe"]:
            y = self._mlp_vec(lyr, xr, lyr["GU"], lyr["D"], mx.array([0, 1], dtype=mx.int32),
                              mx.array([0], dtype=mx.int32), 1)
            return K.hadamard(y, post=lyr["tau_d"], transpose=True)
        idx, w = self.route(lyr, xn)
        idx, w = idx[0], w[0]
        k = idx.shape[0]
        S = lyr["GU"]["S"]
        if not self._ssd_live(lyr):
            slots = lyr["slot"][idx]
            yd = self._mlp_vec(lyr, xr, lyr["GU"], lyr["D"], mx.concatenate([slots, slots + S]), slots, k)
            y = (w[:, None] * yd).sum(0, keepdims=True)
            return K.hadamard(y, post=lyr["tau_d"], transpose=True)
        if self.SSD_DECODE_OVERLAP:
            return self._mlp_decode_ssd(lyr, xn, xr, idx, w)
        # SSD tier present: need the selected experts on the host
        mx.eval(idx, w)
        ids = np.array(idx).tolist()
        slot_np = lyr["slot_np"]
        ram = [j for j, e in enumerate(ids) if slot_np[e] >= 0]
        ssd = [j for j, e in enumerate(ids) if slot_np[e] < 0]
        y = mx.zeros((1, self.arch.hidden), mx.float32)
        if ram:
            sl = mx.array([int(slot_np[ids[j]]) for j in ram], dtype=mx.int32)
            yd = self._mlp_vec(lyr, xr, lyr["GU"], lyr["D"], mx.concatenate([sl, sl + S]), sl, len(ram))
            y = y + (w[mx.array(ram)][:, None] * yd).sum(0, keepdims=True)
        for j in ssd:
            ex = self._ssd_expert(lyr, ids[j])
            yd = self._mlp_vec(lyr, xr, ex["GU"], ex["D"], mx.array([0, 1], dtype=mx.int32),
                               mx.array([0], dtype=mx.int32), 1)
            y = y + w[j] * yd
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    # batch-1 decode of a layer with SSD-tier experts: the RAM experts run on the GPU while the host waits for the
    # routing only, then adds any SSD-tier experts (False: one sync on routing, then everything)
    SSD_DECODE_OVERLAP = True
    # SSD-tier prefetch in decode: this layer's MLP input is also run through the next PREFETCH_AHEAD layers'
    # routers, and the SSD-tier experts among their top PREFETCH_TOPK picks are read in the background
    # (the residual stream changes slowly, so the guesses are often right). 0 = off.
    PREFETCH_AHEAD = 2
    PREFETCH_TOPK = 12

    def _mlp_decode_ssd(self, lyr, xn, xr, idx, w):
        """xn [1, d] MLP input, xr its rotation; idx/w [k] routing -> rotated-back output [1, d]. The routing (and
        the next layers' guessed routing) is queued first, in its own command buffer so the host can read it early;
        then all k selected experts through the gathered kernels with fixed shapes (an SSD-tier pick reads RAM slot
        0 at weight 0), queued too; the host then starts the prefetches and adds the SSD-tier experts it finds."""
        guesses = []
        if self.ssd is not None and self.PREFETCH_AHEAD:
            E = getattr(self.arch, "n_routed", lyr["E"])
            for j in range(lyr["idx"] + 1, min(lyr["idx"] + 1 + self.PREFETCH_AHEAD, len(self.layers))):
                nl = self.layers[j]
                if nl["moe"] and nl["has_ssd"]:
                    r = nl["router"][:E]
                    lg = xn.astype(r.dtype) @ r.T
                    kk = min(self.PREFETCH_TOPK, E)
                    guesses.append((j, mx.argpartition(-lg, kth=kk - 1, axis=-1)[0, :kk]))
        mx.async_eval(idx, *[g for _, g in guesses])
        k, S = idx.shape[0], lyr["GU"]["S"]
        ram = lyr["ram_mask"][idx]
        slots = lyr["slot"][idx]
        yd = self._mlp_vec(lyr, xr, lyr["GU"], lyr["D"], mx.concatenate([slots, slots + S]), slots, k)
        y = (mx.where(ram, w, 0.0)[:, None] * yd).sum(0, keepdims=True)
        mx.async_eval(y)
        ids = np.array(idx)
        for j, g in guesses:
            ex = np.array(g)
            self.ssd.prefetch(j, ex[self.layers[j]["slot_np"][ex] < 0])
        for j in np.nonzero(lyr["slot_np"][ids] < 0)[0]:
            ex = self._ssd_expert(lyr, int(ids[j]))
            ys = self._mlp_vec(lyr, xr, ex["GU"], ex["D"], self._slots01, self._slot0, 1)
            y = y + w[int(j)] * ys
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    # ---- prefill
    def _dense_weights(self, grp: dict, slots: mx.array):
        """Residual weights [k, m, n] fp16 and (optionally) unpacked base factors for the slots."""
        Wr = K.lbnl_dequant(grp, slots, self.L)
        base = None
        if grp["r"] > 0:
            Su = unpack_signs_mx(grp["sU"][slots], grp["r"])          # [k, m, r]
            Sv = unpack_signs_mx(grp["sV"][slots], grp["n"])          # [k, r, n]
            base = dict(Su=Su, Sv=Sv, u1=grp["u1"][slots], mid=grp["mid"][slots], v2=grp["v2"][slots])
        return Wr, base

    def _experts_dense(self, lyr, which: str, experts):
        """Dense rotated weights for a list of expert ids (RAM slots batched, SSD-tier experts loaded on
        demand), in the given order -> (Wr [U, m, n] fp16, base or None)."""
        slot_np = lyr["slot_np"]
        S = lyr["GU"]["S"]
        up = which == "up"
        grp_ram = lyr["D"] if which == "down" else lyr["GU"]
        experts = [int(e) for e in experts]
        if all(slot_np[e] >= 0 for e in experts):
            slots = mx.array([int(slot_np[e]) + (S if up else 0) for e in experts], dtype=mx.int32)
            return self._dense_weights(grp_ram, slots)
        Ws, bases = [], []
        for e in experts:
            if slot_np[e] >= 0:
                grp, s = grp_ram, int(slot_np[e]) + (S if up else 0)
            else:
                ex = self._ssd_expert(lyr, e)
                grp, s = (ex["D"] if which == "down" else ex["GU"]), (1 if up else 0)
            w, b = self._dense_weights(grp, mx.array([s], dtype=mx.int32))
            Ws.append(w)
            bases.append(b)
        base = None
        if bases[0] is not None:
            base = {k: mx.concatenate([b[k] for b in bases]) for k in bases[0]}
        return mx.concatenate(Ws), base

    @staticmethod
    def _gmm(x, Wr, base, idx, sorted_):
        """x [P, 1, n] fp16, idx [P] expert ids -> [P, m]."""
        y = mx.gather_mm(x, Wr.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_)
        if base is not None:
            xv = x * base["v2"][idx][:, None, :]
            t = mx.gather_mm(xv, base["Sv"].swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_)
            t = t * base["mid"][idx][:, None, :]
            yb = mx.gather_mm(t, base["Su"].swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_)
            y = y + yb * base["u1"][idx][:, None, :]
        return y[:, 0, :]

    # experts dequantised together in one prefill chunk (bounds the fp16 temporaries: 32 experts of
    # Qwen3-30B-A3B = 3 x 32 x 2048 x 768 x 2 B = 0.3 GB)
    PREFILL_EXPERT_CHUNK = 32
    # (token, expert) pairs per chunk are padded up to a multiple of this, and the last expert chunk is padded
    # to the full chunk size, so prefill temporaries come in a few repeating sizes that MLX's (size-limited)
    # free-buffer cache can reuse. Without it a 2 GB cache limit cost ~25% prompt speed.
    PREFILL_PAIR_BUCKET = 256

    # multi-token MLP through the trellis matmul kernel (no fp16 weight copies, routing stays on the GPU)
    FUSED_PREFILL = True

    def _prefill_fusable(self, lyr, ssd_ok: bool = False) -> bool:
        """ssd_ok: the RAM experts may go through the trellis matmul even if the layer has SSD-tier experts."""
        GU, D = lyr["GU"], lyr["D"]
        return (self.FUSED_PREFILL and (ssd_ok or not lyr["has_ssd"]) and GU["r"] == 0 and D["r"] == 0
                and K.mm_supported(GU["m"], GU["n"]) and K.mm_supported(D["m"], D["n"]))

    # MoE prefill with at least this many (token, expert) pairs per expert on average uses lbnl_mm's 64-pair tiles
    # (each expert's weights decoded once per 64 pairs, not 32; same output bit for bit). 0 = always 32.
    MM64_PAIRS = 0      # measured on fnext-A, one MoE layer: 32-pair 70 ms vs 64-pair 81 (2048 tokens), 130 vs 145 (4096)

    def _mlp_prefill_fused(self, lyr, xn):
        """xn [N, d] float32 -> [N, d]. (token, expert) pairs are sorted by expert on the GPU and each expert's
        weights are decoded once per 32 pairs inside lbnl_mm."""
        N, d = xn.shape
        f, S = lyr["f"], lyr["GU"]["S"]
        xr = K.hadamard(xn, pre=lyr["sig_gu"])
        if not lyr["moe"]:
            zero, cnt = mx.array([0], dtype=mx.int32), mx.array([N], dtype=mx.int32)
            ygu = K.lbnl_mm(xr, lyr["GU"], zero, zero, cnt, N, ngroups=2, soff=S, L=self.L)
            ar = K.moe_mid(ygu.reshape(2 * N, f), lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], N)
            y = K.lbnl_mm(ar, lyr["D"], zero, zero, cnt, N, L=self.L)[0]
            return K.hadamard(y, post=lyr["tau_d"], transpose=True)
        idx, w = self.route(lyr, xn)
        y_sh = None
        if (self.hc and self.DEQ_MM_TOKENS and N >= self.DEQ_MM_TOKENS and idx.shape[1] == self.arch.top_k + 1
                and lyr["slot_np"][self.arch.n_routed] >= 0):
            # Flash-Next's shared expert (the last column, every token): weights decoded once, dense matmuls
            s0 = int(lyr["slot_np"][self.arch.n_routed])
            ygu = self._deq_mm(xr, lyr["GU"], mx.array([s0, s0 + S], dtype=mx.int32))        # [2, N, f]
            ar = K.moe_mid(ygu.reshape(2 * N, f), lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], N)
            y_sh = self._deq_mm(ar, lyr["D"], mx.array([s0], dtype=mx.int32))[0] * w[:, -1:].astype(mx.float32)
            idx, w = idx[:, :-1], w[:, :-1]
        k, E = idx.shape[1], lyr["E"]
        P = N * k
        flat = idx.reshape(-1)
        order = mx.argsort(flat).astype(mx.int32)
        cnt = mx.zeros((E,), mx.int32).at[flat].add(1)
        off = (mx.cumsum(cnt) - cnt).astype(mx.int32)
        pt = 64 if self.MM64_PAIRS and P >= self.MM64_PAIRS * E else 32
        ygu = K.lbnl_mm(xr, lyr["GU"], lyr["slot"], off, cnt, P, rowidx=order // k, ngroups=2, soff=S, L=self.L, pt=pt)
        ar = K.moe_mid(ygu.reshape(2 * P, f), lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], P)
        yd = K.lbnl_mm(ar, lyr["D"], lyr["slot"], off, cnt, P, L=self.L, pt=pt)[0]   # [P, d], expert-sorted
        ws = w.reshape(-1)[order].astype(mx.float32)
        y = (mx.zeros((N, d), mx.float32) if y_sh is None else y_sh).at[order // k].add(yd * ws[:, None])
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    # up to this many tokens (e.g. speculative-decoding verification) run through the per-token matvec kernels:
    # they decode each weight once per token but spread the work over many threadgroups, while lbnl_mm has too
    # little parallelism for a handful of (token, expert) pairs (Qwen3-30B-A3B: 2 tokens 49 -> ~25 ms)
    FEW_TOKENS = 8
    # 2-3 tokens through single-slot coded groups (dense MLP, token-mixer stages) use the multi-token matvec, which
    # decodes each weight once (kernels.lbnl_matvec_tokens; inputs rounded to fp16). False: the gathered path.
    MULTI_TOKEN_MV = True

    def _mlp_few_tokens(self, lyr, xn):
        """xn [N, d] float32, small N -> [N, d], via the gathered matvec kernels (one x row per slot)."""
        N, d = xn.shape
        S = lyr["GU"]["S"]
        xr = K.hadamard(xn, pre=lyr["sig_gu"])
        if lyr["moe"]:
            idx, w = self.route(lyr, xn)
            k = idx.shape[1]
            slots = lyr["slot"][idx.reshape(-1)]
            xp = mx.repeat(xr, k, axis=0)              # pair p = (token p // k, its (p % k)-th expert)
        else:
            if (self.MULTI_TOKEN_MV and lyr["GU"]["S"] == 1 and K.mvt_supported(lyr["GU"], N)
                    and K.mvt_supported(lyr["D"], N)):
                # dense MLP, 2-3 tokens (speculative check pass): each weight decoded once for all tokens
                y_gu = K.lbnl_matvec_tokens(xr, lyr["GU"], self._slots01, self.L).reshape(2 * N, -1)
                ar = K.moe_mid(y_gu, lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], N)
                yd = K.lbnl_matvec_tokens(ar, lyr["D"], self._slot0, self.L)[0]
                return K.hadamard(yd, post=lyr["tau_d"], transpose=True)
            k, w = 1, None
            slots = mx.zeros((N,), mx.int32)
            xp = xr
        P = N * k
        y_gu = K.lbnl_matvec(mx.concatenate([xp, xp]), lyr["GU"], mx.concatenate([slots, slots + S]), 2 * P, self.L)
        ar = K.moe_mid(y_gu, lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], P)
        yd = K.lbnl_matvec(ar, lyr["D"], slots, P, self.L)
        y = (yd.reshape(N, k, d) * w[..., None]).sum(1) if lyr["moe"] else yd
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    def _mlp_few_tokens_ssd(self, lyr, xn):
        """xn [N, d] float32, small N (speculative-decoding checks), layer with SSD-tier experts -> [N, d]. All N x k
        (token, expert) pairs through the gathered matvec kernels with fixed shapes (an SSD-tier pick reads RAM slot
        0 at weight 0), queued while the host reads the routing; then the SSD-tier picks, each on its token's row."""
        N, d = xn.shape
        S = lyr["GU"]["S"]
        xr = K.hadamard(xn, pre=lyr["sig_gu"])
        idx, w = self.route(lyr, xn)
        mx.async_eval(idx)
        k = idx.shape[1]
        P = N * k
        flat = idx.reshape(-1)
        wf = w.reshape(-1)
        slots = lyr["slot"][flat]
        xp = mx.repeat(xr, k, axis=0)                          # pair p = (token p // k, its (p % k)-th pick)
        y_gu = K.lbnl_matvec(mx.concatenate([xp, xp]), lyr["GU"], mx.concatenate([slots, slots + S]), 2 * P, self.L)
        ar = K.moe_mid(y_gu, lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], P)
        yd = K.lbnl_matvec(ar, lyr["D"], slots, P, self.L)
        y = (yd * mx.where(lyr["ram_mask"][flat], wf, 0.0)[:, None]).reshape(N, k, d).sum(1)
        mx.async_eval(y)
        ids = np.array(flat)
        sp = np.nonzero(lyr["slot_np"][ids] < 0)[0]
        if sp.size:
            rows, outs = [], []
            for j in sp:
                ex = self._ssd_expert(lyr, int(ids[j]))
                t = int(j) // k
                outs.append(wf[int(j)] * self._mlp_vec(lyr, xr[t : t + 1], ex["GU"], ex["D"], self._slots01,
                                                        self._slot0, 1))
                rows.append(t)
            y = y.at[mx.array(np.array(rows, np.int32))].add(mx.concatenate(outs))
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    def mlp_prefill(self, lyr, xn):
        """xn [N, d] float32 -> [N, d]."""
        if xn.shape[0] <= self.FEW_TOKENS and self.FUSED_PREFILL:
            if not self._ssd_live(lyr):
                return self._mlp_few_tokens(lyr, xn)
            if lyr["moe"]:
                return self._mlp_few_tokens_ssd(lyr, xn)
        if self._prefill_fusable(lyr, ssd_ok=not self._ssd_live(lyr)):
            return self._mlp_prefill_fused(lyr, xn)
        if lyr["moe"] and lyr["has_ssd"] and xn.shape[0] > self.FEW_TOKENS and self._prefill_fusable(lyr, ssd_ok=True):
            return self._mlp_prefill_mixed(lyr, xn)
        N, d = xn.shape
        xr = K.hadamard(xn, pre=lyr["sig_gu"]).astype(mx.float16)
        if not lyr["moe"]:
            outs = {}
            for which in ("gate", "up"):
                Wr, base = self._experts_dense(lyr, which, [0])
                outs[which] = self._gmm(xr[:, None, :], Wr, base, mx.zeros((N,), mx.int32), True)
            g = K.hadamard(outs["gate"], post=lyr["tau_g"], transpose=True)
            u = K.hadamard(outs["up"], post=lyr["tau_u"], transpose=True)
            ar = K.hadamard((g * mx.sigmoid(g)) * u, pre=lyr["sig_d"]).astype(mx.float16)
            Wr, base = self._experts_dense(lyr, "down", [0])
            y = self._gmm(ar[:, None, :], Wr, base, mx.zeros((N,), mx.int32), True)
            return K.hadamard(y, post=lyr["tau_d"], transpose=True)
        # MoE: only the experts the tokens were routed to are dequantised, a chunk of experts at a time.
        idx, w = self.route(lyr, xn)
        k = idx.shape[1]
        mx.eval(idx)
        flat = np.array(idx).reshape(-1)
        if self.ssd is not None and lyr["has_ssd"]:
            u = np.unique(flat)
            self.ssd.prefetch(lyr["idx"], u[lyr["slot_np"][u] < 0])
        yd = self._pairs_dense(lyr, xr, np.arange(flat.size) // k, flat).reshape(N, k, d)
        y = (yd * w[..., None]).sum(1)
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    def _mlp_prefill_mixed(self, lyr, xn):
        """MoE prefill of a layer with SSD-tier experts: the RAM experts' pairs through the trellis matmul kernel
        (as _mlp_prefill_fused), only the SSD experts' pairs through dequantised weights."""
        N, d = xn.shape
        f, S = lyr["f"], lyr["GU"]["S"]
        xr = K.hadamard(xn, pre=lyr["sig_gu"])
        idx, w = self.route(lyr, xn)
        y_sh = None
        if (self.hc and self.DEQ_MM_TOKENS and N >= self.DEQ_MM_TOKENS and idx.shape[1] == self.arch.top_k + 1
                and lyr["slot_np"][self.arch.n_routed] >= 0):
            # Flash-Next's shared expert (the last column, every token): weights decoded once, dense matmuls
            s0 = int(lyr["slot_np"][self.arch.n_routed])
            ygu = self._deq_mm(xr, lyr["GU"], mx.array([s0, s0 + S], dtype=mx.int32))        # [2, N, f]
            ar = K.moe_mid(ygu.reshape(2 * N, f), lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], N)
            y_sh = self._deq_mm(ar, lyr["D"], mx.array([s0], dtype=mx.int32))[0] * w[:, -1:].astype(mx.float32)
            idx, w = idx[:, :-1], w[:, :-1]
        k, E = idx.shape[1], lyr["E"]
        P = N * k
        flat = idx.reshape(-1)
        order = mx.argsort(flat).astype(mx.int32)
        cnt = mx.zeros((E,), mx.int32).at[flat].add(1)
        off = (mx.cumsum(cnt) - cnt).astype(mx.int32)
        cnt_ram = mx.where(lyr["ram_mask"], cnt, 0)                    # the kernel skips SSD experts' pairs
        ygu = K.lbnl_mm(xr, lyr["GU"], lyr["slot"], off, cnt_ram, P, rowidx=order // k, ngroups=2, soff=S, L=self.L)
        ar = K.moe_mid(ygu.reshape(2 * P, f), lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], P)
        yd = K.lbnl_mm(ar, lyr["D"], lyr["slot"], off, cnt_ram, P, L=self.L)[0]   # [P, d], expert-sorted
        ram_pair = lyr["ram_mask"][flat[order]]
        yd = mx.where(ram_pair[:, None], yd, 0.0)                     # SSD pairs' rows were never written
        ws = w.reshape(-1)[order].astype(mx.float32)
        y = mx.zeros((N, d), mx.float32).at[order // k].add(yd * ws[:, None])
        mx.eval(idx)
        flat_np = np.array(idx).reshape(-1)
        sp = np.nonzero(lyr["slot_np"][flat_np] < 0)[0]
        if sp.size:
            if self.ssd is not None:      # read all of them in parallel (the chunks below then wait on the reads)
                self.ssd.prefetch(lyr["idx"], np.unique(flat_np[sp]))
            ys = self._pairs_dense(lyr, xr.astype(mx.float16), sp // k, flat_np[sp])   # [n_ssd, d]
            wsp = w.reshape(-1)[mx.array(sp.astype(np.int32))].astype(mx.float32)
            y = y.at[mx.array((sp // k).astype(np.int32))].add(ys * wsp[:, None])
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    def _pairs_dense(self, lyr, xr, tok_np: np.ndarray, ex_np: np.ndarray):
        """(token, expert) pairs -> rotated down outputs [n, d] float32 in the given order, through dequantised
        expert weights (RAM slots or the SSD tier), a chunk of experts at a time. Pairs are sorted by expert so
        each chunk's pairs are one contiguous slice. xr: rotated MLP inputs [N, d] fp16."""
        xr = xr.astype(mx.float16)
        order = np.argsort(ex_np, kind="stable")
        ids_sorted = ex_np[order]
        uniq, starts = np.unique(ids_sorted, return_index=True)
        bounds = np.append(starts, ids_sorted.size)
        tok_np = np.asarray(tok_np)[order].astype(np.int32)
        C, PB = self.PREFILL_EXPERT_CHUNK, self.PREFILL_PAIR_BUCKET
        outs = []
        for c0 in range(0, len(uniq), C):
            ex = uniq[c0 : c0 + C]
            a, b = int(bounds[c0]), int(bounds[min(c0 + C, len(uniq))])
            loc_np = np.repeat(np.arange(len(ex), dtype=np.int32), np.diff(bounds[c0 : c0 + len(ex) + 1]))
            pair_tok = tok_np[a:b]
            pad = -(b - a) % PB
            if pad:  # padded pairs repeat the chunk's last pair (keeps the expert ids sorted); dropped below
                pair_tok = np.concatenate([pair_tok, np.full(pad, pair_tok[-1], np.int32)])
                loc_np = np.concatenate([loc_np, np.full(pad, loc_np[-1], np.int32)])
            if len(ex) < C and len(uniq) > C:
                ex = np.concatenate([ex, np.full(C - len(ex), ex[-1])])
            loc = mx.array(loc_np)
            xc = xr[mx.array(pair_tok)][:, None, :]
            Wg, bg = self._experts_dense(lyr, "gate", ex)
            Wu, bu = self._experts_dense(lyr, "up", ex)
            g = K.hadamard(self._gmm(xc, Wg, bg, loc, True), post=lyr["tau_g"], transpose=True)
            u = K.hadamard(self._gmm(xc, Wu, bu, loc, True), post=lyr["tau_u"], transpose=True)
            ar = K.hadamard((g * mx.sigmoid(g)) * u, pre=lyr["sig_d"]).astype(mx.float16)
            Wd, bd = self._experts_dense(lyr, "down", ex)
            y = self._gmm(ar[:, None, :], Wd, bd, loc, True)
            outs.append(y[: b - a] if pad else y)
        yd = mx.concatenate(outs) if len(outs) > 1 else outs[0]       # [n, d] in sorted order
        inv = mx.array(np.argsort(order).astype(np.int32))
        return yd[inv].astype(mx.float32)

    # ------------------------------------------------------------------ full forward
    def embed_tokens(self, ids):
        e = self.embed
        return mx.dequantize(e["w"][ids], e["s"][ids], e["b"][ids], group_size=e["gs"], bits=e["bits"]).astype(mx.float32)

    # batch-1 decode of all-RAM MoE layers through the fused kernels (False: the step-by-step reference path)
    FUSED_DECODE = True

    def _moe_decode_fused(self, lyr, h, att):
        """h [1, 1, d] float32 residual stream, att [1, 1, d] attention output -> (h_new, fp16 copy), [1, 1, d]."""
        a = self.arch
        d, k = a.hidden, a.top_k
        xr, hcur, w, gus, slots = K.moe_pre(h, att, lyr["post_norm32"], lyr["sig_gu"], lyr["router"], lyr["slot"],
                                            self._eps, lyr["GU"]["S"], k, a.norm_topk_prob)
        y_gu = K.lbnl_matvec(xr, lyr["GU"], gus, 1, self.L)
        ar = K.moe_mid(y_gu, lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], k)
        yd = K.lbnl_matvec(ar, lyr["D"], slots, k, self.L)
        hn, h16 = K.moe_post(yd, w, lyr["tau_d"], hcur)
        return hn.reshape(1, 1, d), h16.reshape(1, 1, d)

    # Prompts are run this many tokens at a time (the caches carry over), so prefill temporaries don't grow with
    # the prompt length. 0 = the whole prompt in one pass; None = 512 in low-memory mode, else 2048.
    # Qwen3.8-27B, 2048-token prompt, peak above the weights: 6.5 GB in one pass, 2.6 GB in 2048-token
    # chunks, 0.9 GB in 512-token chunks. On Qwen3-30B-A3B 512-token chunks cost 7% prompt speed (531 vs 568 tok/s).
    PREFILL_CHUNK = None
    # Multi-token passes queue each token mixer's and each MLP's output for evaluation (mx.async_eval) and keep
    # at most STAGES_IN_FLIGHT + 1 stages queued, so the next stage's graph is built while the GPU runs but
    # temporaries can't pile up. One lazy graph over all layers peaked 2.4 GB higher on Qwen3.8-27B (512 tokens:
    # +3.1 vs +0.74 GB), and unbounded async_eval also piled up (Qwen3-30B-A3B, 512 tokens: +1.95 GB vs +1.13 GB
    # lazy, +0.43 GB with 1 in flight at the same speed). None = 0 in low-memory mode (27B: +0.74 vs +1.10 GB,
    # no speed change; the 30B loses ~4%), else 1.
    PER_STAGE_EVAL = True
    STAGES_IN_FLIGHT = None

    # Flash-Next in low-memory mode still reads prompts in 2048-token chunks with 1 stage in flight when the GPU
    # working set left after loading is at least this many GB (fnext-A, 50.8 GB loaded, 62.3 GB limit: prompts
    # 202 -> 274 tok/s at 2K, 184 -> 226 at 8K, peak +1.7 GB). fnext-B (~57 GB) stays at 512. None = off.
    BIG_CHUNK_HEADROOM_GB = 8.0

    def _big_chunks(self) -> bool:
        if not (self.low_memory and self.hc and self.BIG_CHUNK_HEADROOM_GB is not None):
            return not self.low_memory
        ok = getattr(self, "_big_ok", None)
        if ok is None:
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            free = info.get("max_recommended_working_set_size", 0) - mx.get_active_memory()
            ok = self._big_ok = free >= self.BIG_CHUNK_HEADROOM_GB * 1e9
        return ok

    def _prefill_chunk(self) -> int:
        if self.PREFILL_CHUNK is not None:
            return self.PREFILL_CHUNK
        return 2048 if self._big_chunks() else 512

    def _in_flight(self) -> int:
        if self.STAGES_IN_FLIGHT is not None:
            return self.STAGES_IN_FLIGHT
        return 1 if self._big_chunks() else 0

    def hidden(self, ids: mx.array, caches: list) -> mx.array:
        """ids [1, T] -> final hidden (after the final norm) [1, T, d] float32."""
        C = self._prefill_chunk()
        if C and ids.shape[1] > C:
            outs, streams = [], []
            for s in range(0, ids.shape[1], C):
                outs.append(self._hidden(ids[:, s : s + C], caches))
                mx.eval(outs[-1])
                if self.hc and self.mtp is not None:
                    streams.append(self._stream)
            if streams:
                self._stream = mx.concatenate(streams, axis=1)
            return mx.concatenate(outs, axis=1)
        return self._hidden(ids, caches)

    def mtp_input(self, H: mx.array) -> mx.array:
        """What the MTP head reads for the positions of the last hidden() call: its output H, or for Flash-Next the
        pre-final-mixer multi stream [1, T, hc x d]."""
        return self._stream if self.hc else H

    @staticmethod
    def _cache_arrays(cache) -> list:
        out = [t for t in (getattr(cache, n, None) for n in ("conv", "state", "keys", "values", "idx_tail",
                                                              "idx_pooled")) if t is not None]
        ple = getattr(cache, "ple", None)
        return out + [ple.conv] if ple is not None else out

    # ---- Flash-Next forward
    def _grms(self, x, w):
        """RMSNorm over each hidden-size group of [.., k x h] (float32), times w [k x h]."""
        h = self.arch.hidden
        sh = x.shape
        g = x.reshape(*sh[:-1], sh[-1] // h, h)
        return mx.fast.rms_norm(g, None, self.arch.rms_eps).reshape(sh) * w

    # the hyper-connection read / write through mx.compile (elementwise chains fused: 124 -> 89 us per read + write
    # on Flash-Next decode, ~3.4 ms per token)
    COMPILE_HC = True
    # hyper-connection low-rank mix weights: 16 = fp16 as stored, 8 = MLX 8-bit affine group 64 (quantized at load)
    HC_BITS = 16

    def _hc_fns(self):
        n, h, eps = self.hc, self.arch.hidden, self.arch.rms_eps

        def mm(a, w):
            if isinstance(w, tuple):
                return mx.quantized_matmul(a, *w, transpose=True, group_size=64, bits=8)
            return a @ w.T

        def read(x, norm, down, up):
            sh = x.shape
            hn = mx.fast.rms_norm(x.reshape(*sh[:-1], n, h), None, eps).reshape(sh) * norm
            hn16 = hn.astype(mx.float16)
            m = mm(hn16, down).astype(mx.float32) / n
            m = mx.sigmoid(mm((m * mx.sigmoid(m)).astype(mx.float16), up).astype(mx.float32))
            return (m * hn).reshape(*sh[:-1], n, h).mean(-2), hn16

        def write(x, hn16, y, inject):
            inj = 2 * mx.sigmoid((hn16 @ inject.T).astype(mx.float32) / n)                 # [.., hc]
            return x + (y.astype(mx.float32)[..., None, :] * inj[..., None]).reshape(x.shape)

        return (mx.compile(read), mx.compile(write)) if self.COMPILE_HC else (read, write)

    # decode and check passes (<= FUSED_TOKENS tokens): the hyper-connection read / write as custom kernels
    # (kernels.hc_read / hc_write: 3 dispatches per read + write instead of ~7)
    HC_KERNELS = True

    def _hc_kernel_ok(self, x, hc) -> bool:
        if not self.HC_KERNELS or x.size // x.shape[-1] > self.FUSED_TOKENS:
            return False
        ok = getattr(self, "_hc_kok", None)
        if ok is None:
            dn = hc["down"][0] if isinstance(hc["down"], tuple) else hc["down"]
            ok = self._hc_kok = K.hc_kernels_ok(self.hc, self.arch.hidden, dn.shape[0])
        return ok

    def _hc_read(self, hc: dict, x):
        """Hyper-connection read of the streams x [.., hc x h] float32 -> (mixed input [.., h] float32, the normed
        streams in fp16 for the write)."""
        if self._hc_kernel_ok(x, hc):
            return K.hc_read(x, hc["norm"], hc["down"], hc["up"], self.hc, self.arch.rms_eps)
        if self._hcf is None:
            self._hcf = self._hc_fns()
        return self._hcf[0](x, hc["norm"], hc["down"], hc["up"])

    def _hc_write(self, hc: dict, x, hn16, y):
        """Inject the block output y [.., h] into every stream with per-token weights 2 sigmoid(.)."""
        if self._hc_kernel_ok(x, hc):
            return K.hc_write(x, hn16, y, hc["inject"], self.hc)
        if self._hcf is None:
            self._hcf = self._hc_fns()
        return self._hcf[1](x, hn16, y, hc["inject"])

    # read the n-gram table from the model dir's 6-bit copy (lbmac ngram-q6) when there is one; False: the original
    # BF16 table in the source checkpoint
    NGRAM_Q6 = True

    def _ngram_table(self):
        if self._ngram is None:
            from ..arch import NgramTable
            from ..ckpt import Checkpoint
            from .. import ngram_q6

            q6 = self.dir / ngram_q6.FILE
            if self.NGRAM_Q6 and q6.exists():
                self._ngram = ngram_q6.NgramTableQ6(q6)
                return self._ngram
            src = self.meta.get("external_source")
            if not src or not Path(src).exists():
                raise FileNotFoundError(f"this model reads its n-gram embeddings from the original checkpoint "
                                        f"({src!r}), which isn't there")
            li = next(iter(self.arch.ple_layers))
            self._ngram = NgramTable(Checkpoint(src), self.arch.layer_prefix(li) + "ple.ple_embedding.")
        return self._ngram

    def _ngram_rows(self, ple: dict, st: PLEState, ids: np.ndarray) -> np.ndarray:
        """Global n-gram table rows [T, (n-1) x heads_per_ngram] for the new tokens (arch.ngram_rows with the last
        n-1 tokens carried in st: n-grams never reach back past an EOS; EOS before the sequence)."""
        a = self.arch
        n, eos, hp = a.ngram_size, a.eos, a.heads_per_ngram
        hist = np.concatenate([st.ctx, ids.astype(np.int64)])
        pos = np.arange(hist.size)
        eos_pos = np.where(hist == eos, pos, -1)
        prev = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
        in_seg = pos - (prev + 1)
        shifted = [np.where((in_seg >= s) & (pos - s >= 0), hist[np.maximum(pos - s, 0)], eos) for s in range(n)]
        mult, sizes, offs = ple["mult"], ple["sizes"], ple["offsets"]
        blocks = []
        for ng in range(2, n + 1):
            mixed = shifted[0] * mult[0]
            for p in range(1, ng):
                mixed = np.bitwise_xor(mixed, shifted[p] * mult[p])
            hs = slice((ng - 2) * hp, (ng - 1) * hp)
            blocks.append(np.remainder(mixed[:, None], sizes[hs]) + offs[hs])
        st.ctx = hist[hist.size - (n - 1):]
        return np.concatenate(blocks, -1)[-ids.size:]

    def _ple_start(self, lyr, ids_np: np.ndarray, st: PLEState):
        """Start the n-gram table reads for _ple on a background thread (they need only the token ids), so the
        SSD works while the GPU runs the layers before. Returns (context before, future of the rows)."""
        ctx_before = st.ctx.copy()
        rows = self._ngram_rows(lyr["ple"], st, ids_np)
        tab = self._ngram_table()
        if LBNLModel._ple_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            LBNLModel._ple_pool = ThreadPoolExecutor(1, thread_name_prefix="ple")
        return ctx_before, LBNLModel._ple_pool.submit(tab.lookup_np, rows)

    _ple_pool = None

    def _ple(self, lyr, x, ids_np: np.ndarray, st: PLEState, started=None):
        """PLE before the block: hashed n-gram embeddings gate a value into every stream, plus a dilated causal
        depthwise conv (arch.Qwen4ExpArch.pre_block). x [1, T, hc x h] float32. started: _ple_start's result."""
        a, p = self.arch, lyr["ple"]
        n, h = self.hc, a.hidden
        T = ids_np.size
        if started is None:
            ctx_before = st.ctx.copy()
            emb = self._ngram_table().lookup_np(self._ngram_rows(p, st, ids_np))
        else:
            ctx_before, fut = started
            emb = fut.result()
        emb = mx.array(emb).reshape(1, T, -1)
        key = self._grms(emb @ p["key"].T, p["norm_key"]).reshape(1, T, n, h)
        value = emb @ p["value"].T
        q = self._grms(x, p["norm_query"]).reshape(1, T, n, h)
        gate = (key * q).sum(-1, keepdims=True) / math.sqrt(h)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gv = (mx.sigmoid(gate) * value[:, :, None, :]).reshape(1, T, n * h)
        hist = mx.concatenate([st.conv, self._grms(gv, p["norm_conv"])], axis=1)   # [1, pad + T, hc x h]
        pad, dil = st.conv.shape[1], a.ngram_size
        if st.track and T > 1:
            st.hist = (ctx_before, ids_np.astype(np.int64), hist)
        st.conv = mx.contiguous(hist[:, hist.shape[1] - pad :])
        w = p["conv_w"]
        c = hist[:, 0:T] * w[:, 0]
        for j in range(1, a.ple_conv_kernel):
            c = c + hist[:, j * dil : j * dil + T] * w[:, j]
        return x + gv + c * mx.sigmoid(c)

    # ---- Flash-Next batch-1 decode through the fused kernels
    # Flash-Next 1-3 token passes (decode, and speculative-decoding checks) through the fused kernels
    FUSED_TOKENS = 3
    # Flash-Next fused decode: queue the graph built so far every N layers (async_eval), so the GPU runs while Python
    # builds the next layers. 0 = build the whole token, then evaluate.
    DECODE_STAGE = 4          # measured on fnext-B all-RAM: 0 -> 16.4 tok/s, 4 -> 19.6, 8 -> 19.5, 16 -> 18.0

    def _mvT(self, x, g):
        """x [T, n] rotated inputs (T = 1..3) through one single-slot coded group -> [T, m] rotated outputs, each
        weight decoded once for all T (3 inputs at 4-5 bits split 2 + 1: the 3-input kernel spills registers)."""
        T = x.shape[0]
        if T == 1:
            return K.lbnl_matvec(x, g, self._slot0, 1, self.L)
        if not self.MULTI_TOKEN_MV:          # one row per token, float32 inputs (exactly the 1-token kernel)
            return K.lbnl_matvec(x, g, mx.zeros((T,), mx.int32), T, self.L)
        if T == 3 and self._kmax(g) >= 4 and K.mvt_supported(g, 2):
            return mx.concatenate([K.lbnl_matvec_tokens(x[:2], g, self._slot0, self.L)[0],
                                   K.lbnl_matvec(x[2:], g, self._slot0, 1, self.L)])
        if K.mvt_supported(g, T):
            return K.lbnl_matvec_tokens(x, g, self._slot0, self.L)[0]
        return K.lbnl_matvec(x, g, mx.zeros((T,), mx.int32), T, self.L)

    def _deltanet_fused_tokens(self, lyr, xr, hn16, cache: DeltaCache):
        """T = 1..3 tokens of Gated DeltaNet: the projections decode each weight once for all tokens, then per token
        the fused dn_pre -> gated-delta step -> dn_post kernels (the 1-token decode path's own ops, so a check pass
        matches plain decoding closely). With cache.track every token's (conv tail, state) is kept: rewind picks one.
        xr [T, d] rotated input, hn16 [T, d] -> out_proj output, still rotated [T, d]."""
        from mlx_lm.models.gated_delta import gated_delta_kernel

        a = self.arch
        nk, nv, dk, dv = a.lin_nk, a.lin_nv, a.lin_dk, a.lin_dv
        g_qkv, g_z = lyr["mix_in"]["groups"]
        g_out = lyr["mix_out"]["groups"][0]
        T = xr.shape[0]
        if cache.conv is None:
            cache.conv = mx.zeros((1, a.conv_kernel - 1, a.conv_dim), mx.float32)
        if cache.state is None:
            cache.state = mx.zeros((1, nv, dv, dk), mx.float32)
        t_all = K.had_blocks(self._mvT(xr, g_qkv))
        tz_all = self._mvT(xr, g_z)
        ba = hn16 @ self._baT(lyr)
        hist = [(cache.conv, cache.state)] if (cache.track and T > 1) else None
        xos = []
        for i in range(T):
            one = T == 1                       # one token: whole arrays, no slice nodes
            q, k, v, cache.conv, g, beta = K.dn_pre(t_all if one else t_all[i : i + 1], g_qkv["sig_out"], cache.conv,
                                                     lyr["conv_w"], ba if one else ba[i : i + 1], lyr["A_log"],
                                                     lyr["dt_bias"], self._qs, nk, nv, dk, dv, shaped=True)
            o, cache.state = gated_delta_kernel(q, k, v, g, beta, cache.state)
            xos.append(K.dn_post(o, tz_all if one else tz_all[i : i + 1], g_z["sig_out"], lyr["gnorm"],
                                 g_out["sig_in"], self._eps, dv, sigmoid_gate=a.gate_act == "sigmoid"))
            if hist is not None:
                hist.append((cache.conv, cache.state))
        cache.offset += T
        cache.hist = None
        cache.hist_tok = hist
        return self._mvT(mx.concatenate(xos) if T > 1 else xos[0], g_out)

    @staticmethod
    def _baT(lyr) -> mx.array:
        """The DeltaNet b/a projection transposed once (a .T in the decode step is a graph node every token)."""
        if "baT" not in lyr:
            lyr["baT"] = mx.contiguous(lyr["ba"].T)
            mx.eval(lyr["baT"])
        return lyr["baT"]

    def _hc_mixer_decode(self, lyr, xin, cache, rot_out: bool = False):
        """xin [T, d] float32 (hyper-connection mixes, T = 1..3) -> mixer output [T, d] float32, via the fused
        DeltaNet kernels or the attention projections with one shared input rotation. rot_out: return the output
        still rotated, as ("rot", rows, weights, post) for _hc_write_out (the rotation then runs in the write)."""
        T = xin.shape[0]
        if not lyr["mix_fused"]:
            return self.attention(lyr, xin.reshape(1, T, -1).astype(mx.float16), cache).reshape(T, -1)
        g0 = lyr["mix_in"]["groups"][0]
        g_out = lyr["mix_out"]["groups"][0]
        xr = K.hadamard(xin, pre=g0["sig_in"])
        if lyr["kind"] == "linear":
            y = self._deltanet_fused_tokens(lyr, xr, xin.astype(mx.float16), cache)
        else:
            mask = self._qsa_mask(lyr, xin.reshape(1, T, -1).astype(mx.float16), cache) if "idx_qk" in lyr else None
            outs = [K.hadamard(self._mvT(xr, g), post=g["sig_out"], transpose=True).reshape(1, T, g["m"])
                    for g in lyr["mix_in"]["groups"]]
            o = self._gated_attention_core(lyr, *outs, cache, 1, T, mask=mask)
            y = self._mvT(K.hadamard(o.reshape(T, -1), pre=g_out["sig_in"]), g_out)
        if rot_out:
            return ("rot", y, self._ones(T), g_out["sig_out"])
        return K.hadamard(y, post=g_out["sig_out"], transpose=True)

    def _ones(self, n: int) -> mx.array:
        c = self.__dict__.setdefault("_ones_c", {})
        if n not in c:
            c[n] = mx.ones((n,), mx.float32)
        return c[n]

    def _hc_write_out(self, hc: dict, x, hn16, y, T: int):
        """_hc_write for a block output that may still be rotated (("rot", rows, weights, post) from rot_out)."""
        if isinstance(y, tuple):
            _, rows, wv, post = y
            if self._hc_kernel_ok(x, hc):
                return K.hc_write_rot(x, hn16, rows, wv, post, hc["inject"], self.hc)
            ke = rows.shape[0] // T
            y = K.hadamard((rows * wv[:, None]).reshape(T, ke, -1).sum(1), post=post, transpose=True)
        return self._hc_write(hc, x, hn16, K._rs(y, (*x.shape[:-1], y.shape[-1])))

    def _hc_moe_decode(self, lyr, xin, rot_out: bool = False):
        """xin [T, d] float32 MoE inputs (T = 1..3) -> MoE outputs [T, d] float32: hc_moe_pre (router, top-k + shared
        expert, input rotation, for every token), gathered gate+up over all T(k+1) pairs, moe_mid, gathered down, then
        the weighted sum (moe_post for one token). SSD-tier picks: the host reads the expert ids (queued in their own
        command buffer so they arrive early), starts the prefetches for the next layers' guessed SSD experts, and adds
        any SSD-tier expert it finds on its token's row."""
        a = self.arch
        T = xin.shape[0]
        k1 = a.top_k + 1
        P = T * k1
        S = lyr["GU"]["S"]
        live = self._ssd_live(lyr)
        xr, w, wraw, gus, slots, ids = K.hc_moe_pre(xin, lyr["sig_gu"], lyr["router"], lyr["slot_raw"], S, a.top_k,
                                                    a.norm_topk_prob, ram_only=self.RAM_ONLY and lyr["has_ssd"])
        guesses = []
        if live:
            if self.ssd is not None and self.PREFETCH_AHEAD:
                E = a.n_routed
                for j in range(lyr["idx"] + 1, min(lyr["idx"] + 1 + self.PREFETCH_AHEAD, len(self.layers))):
                    nl = self.layers[j]
                    if nl["moe"] and nl["has_ssd"]:
                        kk = min(self.PREFETCH_TOPK, E)
                        lg = xin[-1:].astype(mx.float16) @ nl["router"][:E].T
                        guesses.append((j, mx.argpartition(-lg, kth=kk - 1, axis=-1)[0, :kk]))
            mx.async_eval(ids, wraw, *[g for _, g in guesses])
        if T == 1:
            xg = xr
        else:
            xp = mx.repeat(xr, k1, axis=0)
            xg = mx.concatenate([xp, xp])
        y_gu = K.lbnl_matvec(xg, lyr["GU"], gus, 1 if T == 1 else 2 * P, self.L)
        yd = K.lbnl_matvec(K.moe_mid(y_gu, lyr["tau_g"], lyr["tau_u"], lyr["sig_d"], P), lyr["D"], slots, P, self.L)
        extra = []                                     # (token row, weight, rotated output) of SSD-tier picks
        if live:
            mx.async_eval(yd)
            ids_np = np.array(ids)
            for j, g in guesses:
                ex = np.array(g)
                self.ssd.prefetch(j, ex[self.layers[j]["slot_np"][ex] < 0])
            for p_ in np.nonzero(lyr["slot_np"][ids_np] < 0)[0]:
                t = int(p_) // k1
                ex = self._ssd_expert(lyr, int(ids_np[p_]))
                extra.append((t, wraw[int(p_)], self._mlp_vec(lyr, xr[t : t + 1], ex["GU"], ex["D"], self._slots01,
                                                              self._slot0, 1)))
        if rot_out and not extra:                      # weighted sum + output rotation in the write kernel
            return ("rot", yd, w, lyr["tau_d"])
        if T == 1:
            if extra:
                yd = mx.concatenate([yd] + [e[2] for e in extra])
                w = mx.concatenate([w, mx.stack([e[1] for e in extra])])
            y, _ = K.moe_post(yd, w, lyr["tau_d"], self._zero_d)
            return y.reshape(1, -1)
        y = (yd * w[:, None]).reshape(T, k1, -1).sum(1)
        if extra:
            y = y.at[mx.array(np.array([e[0] for e in extra], np.int32))].add(
                mx.concatenate([e[1] * e[2] for e in extra]))
        return K.hadamard(y, post=lyr["tau_d"], transpose=True)

    # ---- directional ablation (Flash-Next): remove k unit directions from every hyper-connection stream after the
    # embedding and after each listed layer's mixer and MoE writes -- the run-time form of weight orthogonalisation
    # ("abliteration"). None = off. Set with set_ablation(); _capture collects streams for finding directions.
    ablation = None
    _capture = None

    def set_ablation(self, dirs, alpha: float = 1.0, layers=None):
        """dirs [k, h] (or [h]): directions to remove (orthonormalised here); alpha: 1 = remove exactly, > 1
        overshoots; layers: block indices whose writes are ablated (default all). dirs None = off."""
        if dirs is None:
            self.ablation = None
            return
        n, d = self.hc, self.arch.hidden
        r = np.asarray(dirs, np.float64)
        per_stream = r.ndim == 3                                   # [hc, k, h]: each stream its own directions
        if per_stream:
            assert r.shape[0] == n and r.shape[2] == d, r.shape
            R = mx.array(np.stack([np.linalg.qr(x.T)[0].T for x in r]).astype(np.float32))   # [hc, k, h]
        else:
            q, _ = np.linalg.qr(r.reshape(-1, d).T)                # [h, k] orthonormal columns
            R = mx.array(q.T.astype(np.float32))                   # [k, h]
        L = set(range(len(self.layers))) if layers is None else set(int(i) for i in layers)
        self.ablation = dict(R=R, alpha=float(alpha), layers=L, fn=self._ablate_fn(float(alpha), per_stream))

    ABLATION_FILE = "ablation.npz"

    def load_ablation(self, path=None):
        """Load directions saved next to the model (dirs [k, h] or [hc, k, h], alpha, optional layers)."""
        z = np.load(path or self.dir / self.ABLATION_FILE)
        layers = z["layers"].tolist() if "layers" in z.files else None
        self.set_ablation(z["dirs"], alpha=float(z["alpha"]), layers=layers)
        return self.ablation

    def _ablate_fn(self, alpha: float, per_stream: bool = False):
        n, d = self.hc, self.arch.hidden

        def f(h, R):
            s = h.reshape(-1, n, d)
            return (s - alpha * ((s @ R.T) @ R)).reshape(h.shape)

        def g(h, R):                                               # R [hc, k, h]
            s = h.reshape(-1, n, 1, d)
            p = (s * R).sum(-1, keepdims=True)                     # [N, hc, k, 1]
            return (s[:, :, 0] - alpha * (p * R).sum(2)).reshape(h.shape)

        return mx.compile(g if per_stream else f)

    def _ablate(self, h, abl):
        return abl["fn"](h, abl["R"])

    def _hidden_hc(self, ids: mx.array, caches: list) -> mx.array:
        """Flash-Next: [1, T] -> lm_head input [1, T, h] float32. Each block reads its mixer and MoE inputs from the
        hc residual streams and writes the outputs back (hyper-connections); block 1 first adds the PLE n-grams."""
        B, T = ids.shape
        assert B == 1, "Flash-Next runtime: batch 1"
        decode = T == 1
        ids_np = np.array(ids[0]) if any(l.get("ple") is not None for l in self.layers) else None
        h = mx.tile(self.embed_tokens(ids), (1, 1, self.hc))
        d = self.arch.hidden
        staged = self.PER_STAGE_EVAL and T > self.FEW_TOKENS
        in_flight = self._in_flight()
        queue = []

        def stage(cache):
            mx.async_eval(h, *self._cache_arrays(cache))
            queue.append(h)
            if len(queue) > in_flight:
                mx.eval(queue.pop(0))

        fused = self.FUSED_DECODE and T <= self.FUSED_TOKENS
        ds = self.DECODE_STAGE if (fused and not staged) else 0
        flat = fused and self.HC_KERNELS        # streams as [T, hc x h] (no reshape nodes around every kernel)
        if flat:
            h = h.reshape(T, -1)
        abl = self.ablation
        if abl is not None:
            h = self._ablate(h, abl)
        cap = self._capture
        ple_started = {li: self._ple_start(lyr, ids_np, cache.ple) for li, (lyr, cache) in
                       enumerate(zip(self.layers, caches)) if lyr.get("ple") is not None and li > 0 and staged}
        for li, (lyr, cache) in enumerate(zip(self.layers, caches)):
            if ds and li and li % ds == 0:
                mx.async_eval(h, *self._cache_arrays(caches[li - 1]))   # the GPU starts while Python builds on
            if lyr.get("ple") is not None:
                h = self._ple(lyr, h.reshape(1, T, -1), ids_np, cache.ple, ple_started.get(li))
                if flat:
                    h = h.reshape(T, -1)
            xin, hn16 = self._hc_read(lyr["hc_attn"], h)
            if fused:
                att = self._hc_mixer_decode(lyr, K._rs(xin, (T, d)), cache, rot_out=self.HC_KERNELS)
            else:
                att = self.attention(lyr, xin.astype(mx.float16), cache)
            h = self._hc_write_out(lyr["hc_attn"], h, hn16, att, T)
            if abl is not None and li in abl["layers"]:
                h = self._ablate(h, abl)
            if staged:
                stage(cache)
            elif decode and self._ssd_live(lyr) and self.SSD_DECODE_OVERLAP:
                mx.async_eval(h)        # the GPU starts on the mixer while the host builds the routing
            xin, hn16 = self._hc_read(lyr["hc_mlp"], h)
            xin = K._rs(xin, (T, d))
            if fused and lyr.get("hc_fused"):
                y = self._hc_moe_decode(lyr, xin, rot_out=self.HC_KERNELS)
            else:
                y = self.mlp_decode(lyr, xin) if decode else self.mlp_prefill(lyr, xin)
            h = self._hc_write_out(lyr["hc_mlp"], h, hn16, y, T)
            if abl is not None and li in abl["layers"]:
                h = self._ablate(h, abl)
            if cap is not None:
                cap.append(h.reshape(T, -1)[cap.pos])
            if staged:
                stage(cache)
        if flat:
            h = h.reshape(1, T, -1)
        self._stream = h
        return self._hc_read(self.final_hc, h)[0]

    def _hidden(self, ids: mx.array, caches: list) -> mx.array:
        a = self.arch
        B, T = ids.shape
        if self.hc:
            return self._hidden_hc(ids, caches)
        decode = T == 1 and B == 1
        if decode and self.FUSED_DECODE and self._hyb:
            return self._hybrid_decode(ids, caches)
        h = self.embed_tokens(ids)
        d = h.shape[-1]
        staged = self.PER_STAGE_EVAL and T > self.FEW_TOKENS
        in_flight = self._in_flight()
        queue = []

        def stage(cache):
            mx.async_eval(h, *self._cache_arrays(cache))
            queue.append(h)
            if len(queue) > in_flight:
                mx.eval(queue.pop(0))       # waits for that stage

        pos = mx.array([caches[0].offset], dtype=mx.int32) if decode and self.FUSED_DECODE else None
        h16 = None  # fp16 copy of h when the previous fused layer already produced it
        for lyr, cache in zip(self.layers, caches):
            hn = mx.fast.rms_norm(h16 if h16 is not None else h.astype(mx.float16), lyr["in_norm"], a.rms_eps)
            att = self.attention(lyr, hn, cache, pos)
            if decode and lyr["fused"] and self.FUSED_DECODE:
                h, h16 = self._moe_decode_fused(lyr, h, att)
                continue
            h16 = None
            h = h + att.astype(mx.float32)
            if staged:
                stage(cache)
            hn2 = mx.fast.rms_norm(h, lyr["post_norm32"], a.rms_eps).reshape(B * T, d)
            y = self.mlp_decode(lyr, hn2) if decode else self.mlp_prefill(lyr, hn2)
            h = h + y.reshape(B, T, d)
            if staged:
                stage(cache)
        return mx.fast.rms_norm(h, self.final_norm32, a.rms_eps)

    def logits(self, hfin: mx.array) -> mx.array:
        return qmm(hfin.astype(mx.float16), self.lm_head).astype(mx.float32)

    def __call__(self, ids: mx.array, caches: list) -> mx.array:
        return self.logits(self.hidden(ids, caches))

    def last_logits(self, ids: mx.array, caches: list) -> mx.array:
        """Logits of the last position only [1, vocab] (a prompt doesn't need the lm_head on every position)."""
        return self.logits(self.hidden(ids, caches)[:, -1, :])

    def rewind(model, caches: list, keep: int):
        """Keep the first ``keep`` tokens of the last multi-token pass in every cache (DeltaCaches need ``track``)."""
        for i, c in enumerate(caches):
            st = getattr(c, "ple", None)
            if st is not None and st.hist is not None:
                ctx0, ids_p, hist = st.hist
                T = ids_p.size
                if keep < T:
                    n1 = ctx0.size
                    st.ctx = np.concatenate([ctx0, ids_p[:keep]])[-n1:]
                    pad = hist.shape[1] - T
                    st.conv = mx.contiguous(hist[:, keep : keep + pad])
                st.hist = None
            if isinstance(c, QSACache) and c.qsa_hist is not None:
                tail0, pooled0, kraw, off0 = c.qsa_hist
                if keep < kraw.shape[0]:
                    c.idx_tail, c.idx_pooled = tail0, pooled0
                    if keep:
                        model._qsa_keys(model.layers[i], c, kraw[:keep], off0)
                c.qsa_hist = None
            if isinstance(c, DeltaCache):
                c.rewind(keep)
            else:
                T = c.last_T
                if keep < T:
                    c.offset -= T - keep

    def new_cache(self):
        if not self.hc:
            return [DeltaCache() if lyr.get("kind") == "linear" else KVCache() for lyr in self.layers]
        a = self.arch
        out = []
        for lyr in self.layers:
            c = DeltaCache() if lyr.get("kind") == "linear" else (QSACache() if "idx_qk" in lyr else KVCache())
            if lyr.get("ple") is not None:
                c.ple = PLEState(a.ngram_size - 1, a.eos, (a.ple_conv_kernel - 1) * a.ngram_size, a.stream_dim)
            out.append(c)
        return out
