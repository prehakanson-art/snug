"""MTP (multi-token prediction) head of Qwen3.5 / Qwen3.8 models, used as the drafter for self-speculative decoding.

The checkpoint's ``mtp.*`` tensors (one layer, ~0.43B params on Qwen3.8-27B) predict the token after next:

    e = RMSNorm(embed(token[t+1]), pre_fc_norm_embedding)
    h = RMSNorm(hidden[t], pre_fc_norm_hidden)        hidden = the main model's final (post-norm) hidden state
    x = fc([e | h])                                   [d, 2d]
    x = one decoder layer (gated full attention + dense MLP, the main model's full-attention layer design)
    logits[t+2] = lm_head(RMSNorm(x, mtp.norm))      embeddings and lm_head are the main model's

Entry t of the head's KV cache holds (token t+1, hidden t); RoPE uses t (only relative positions matter). A draft
of k tokens feeds the head's own output hidden back in for steps 2..k; those entries are provisional and replaced
by entries built from the main model's hidden states once the drafts are checked.

``pack`` writes ``mtp.safetensors`` next to a packed model (affine-quantised linears, fp16 norms with the
zero-centred 1 added); ``LBNLModel`` loads it when present.
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

MTP_FILE = "mtp.safetensors"
LINEARS = ("fc", "layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj",
           "layers.0.self_attn.o_proj", "layers.0.mlp.gate_proj", "layers.0.mlp.up_proj", "layers.0.mlp.down_proj")
NORMS = ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm", "layers.0.input_layernorm",
         "layers.0.post_attention_layernorm", "layers.0.self_attn.q_norm", "layers.0.self_attn.k_norm")


def has_mtp(source_dir) -> bool:
    from ..ckpt import Checkpoint

    ck = Checkpoint(source_dir)
    return ck.has("mtp.fc.weight") or ck.has("mtp.fc_hidden.weight")


def pack(source_dir, model_dir, bits: int = 4, group_size: int = 64) -> Path:
    """Original checkpoint's mtp.* -> model_dir/mtp.safetensors. Returns the path."""
    import torch

    from ..ckpt import Checkpoint

    ck = Checkpoint(source_dir)
    if ck.has("mtp.fc_hidden.weight"):
        return pack_hc(ck, source_dir, model_dir, expert_bits=bits, group_size=group_size)
    if not ck.has("mtp.fc.weight"):
        raise ValueError(f"{source_dir} has no MTP head (mtp.fc.weight)")
    out = {}
    for n in LINEARS:
        w = mx.array(ck.get(f"mtp.{n}.weight", torch.float32).numpy()).astype(mx.float16)
        q, s, b = mx.quantize(w, group_size=group_size, bits=bits)
        out[f"{n}.weight"], out[f"{n}.scales"], out[f"{n}.biases"] = q, s.astype(mx.float16), b.astype(mx.float16)
        mx.eval(out[f"{n}.weight"], out[f"{n}.scales"], out[f"{n}.biases"])
    for n in NORMS:   # Checkpoint.get adds the zero-centred 1
        out[f"{n}.weight"] = mx.array(ck.get(f"mtp.{n}.weight", torch.float32).numpy()).astype(mx.float16)
    p = Path(model_dir) / MTP_FILE
    mx.save_safetensors(str(p), out, metadata=dict(bits=str(bits), group_size=str(group_size),
                                                   source=str(source_dir)))
    return p


class MTPHead:
    def __init__(self, model, path):
        W, meta = mx.load(str(path), return_metadata=True)
        gs, bits = int(meta.get("group_size", 64)), int(meta.get("bits", 4))
        self.m = model
        a = model.arch

        def q(*names):
            parts = [dict(w=W[n + ".weight"], s=W[n + ".scales"], b=W[n + ".biases"]) for n in names]
            return dict(gs=gs, bits=bits, **{t: mx.concatenate([p[t] for p in parts]) if len(parts) > 1 else parts[0][t]
                                            for t in ("w", "s", "b")})

        p = "layers.0."
        self.fc = q("fc")
        self.qkv = q(p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj")
        self.qkv_sizes = (2 * a.n_heads * a.head_dim, a.n_kv * a.head_dim, a.n_kv * a.head_dim)
        self.o = q(p + "self_attn.o_proj")
        self.gu = q(p + "mlp.gate_proj", p + "mlp.up_proj")
        self.f = W[p + "mlp.gate_proj.weight"].shape[0]
        self.down = q(p + "mlp.down_proj")
        f32 = lambda n: W[n + ".weight"].astype(mx.float32)
        self.n_e, self.n_h, self.n_out = f32("pre_fc_norm_embedding"), f32("pre_fc_norm_hidden"), f32("norm")
        self.in_norm = W[p + "input_layernorm.weight"]
        self.post_norm32 = f32(p + "post_attention_layernorm")
        self.lyr = dict(q_norm=W[p + "self_attn.q_norm.weight"], k_norm=W[p + "self_attn.k_norm.weight"])
        self.bytes = sum(v.nbytes for v in W.values())
        mx.eval([v for v in W.values()])

    def __call__(self, tokens: mx.array, hidden: mx.array, cache) -> mx.array:
        """tokens [1, T] int32 (each the token after its hidden's position), hidden [1, T, d] float32 (main model,
        after its final norm) -> the head's output hidden [1, T, d] float32 (after mtp.norm)."""
        from .model import qmm

        m, a = self.m, self.m.arch
        B, T = tokens.shape
        eps = a.rms_eps
        e = mx.fast.rms_norm(m.embed_tokens(tokens), self.n_e, eps)
        h = mx.fast.rms_norm(hidden.astype(mx.float32), self.n_h, eps)
        x = qmm(mx.concatenate([e, h], axis=-1).astype(mx.float16), self.fc).astype(mx.float32)
        xn = mx.fast.rms_norm(x.astype(mx.float16), self.in_norm, eps)
        y = qmm(xn, self.qkv)
        n1, n2, _ = self.qkv_sizes
        o = m._gated_attention_core(self.lyr, y[..., :n1], y[..., n1:n1 + n2], y[..., n1 + n2:], cache, B, T)
        x = x + qmm(o, self.o).astype(mx.float32)
        xn = mx.fast.rms_norm(x, self.post_norm32, eps).astype(mx.float16)
        gu = qmm(xn, self.gu).astype(mx.float32)
        g, u = gu[..., :self.f], gu[..., self.f:]
        x = x + qmm((g * mx.sigmoid(g) * u).astype(mx.float16), self.down).astype(mx.float32)
        return mx.fast.rms_norm(x, self.n_out, eps)


class MTPDrafter:
    """Drafts with the MTP head. feed() appends entries built from the main model's hidden states (first dropping
    the provisional entries of the last draft); propose(k) drafts k tokens (lazy, no GPU sync)."""

    def __init__(self, model):
        from .model import KVCache

        if model.mtp is None:
            raise ValueError("model has no MTP head (mtp.safetensors)")
        self.m = model
        self.cache = KVCache()
        self.prov = 0
        self.g = None
        self.logits = None

    def feed(self, tokens, hidden: mx.array):
        if self.prov:
            self.cache.offset -= self.prov
            self.prov = 0
        t = mx.array(np.asarray(tokens, dtype=np.int32)[None]) if not isinstance(tokens, mx.array) else tokens
        hl, hn = self._split(self.m.mtp(t.reshape(1, -1), hidden, self.cache))
        self.g = hn[:, -1:]
        self.logits = self.m.logits(hl[:, -1:])[0, 0]

    @staticmethod
    def _split(out):
        """(lm_head input, next-step input): the same hidden for Qwen3.5 heads, (mixed, multi stream) for Flash-Next."""
        return out if isinstance(out, tuple) else (out, out)

    def propose(self, k: int) -> mx.array:
        d = [mx.argmax(self.logits).astype(mx.int32)]
        g = self.g
        for _ in range(1, k):
            hl, g = self._split(self.m.mtp(d[-1].reshape(1, 1), g, self.cache))
            self.prov += 1
            d.append(mx.argmax(self.m.logits(hl)[0, 0]).astype(mx.int32))
        return mx.stack(d)



# ----------------------------------------------------------------------------- Qwen3.8-Flash-Next (qwen4_exp) MTP
# The head (vLLM's qwen4_exp MTP; transformers ignores mtp.*) predicts token t+2 from the main model's PRE-final-mixer
# multi stream S[t] [hc x d] and the embedding of token t+1:
#     s = RMSNorm(S[t], pre_fc_norm_hidden)            one norm over the whole hc x d width (zero-centred 1 + w)
#     x_j = fc_hidden(s_j)                              per stream j, the same [d, d] weight
#     e = fc_embedding(RMSNorm(embed(token[t+1]), pre_fc_norm_embedding))
#     x_j += e                                          the embedding added as a residual to every stream
#     x = one Flash-Next decoder layer (hyper-connections, gated full attention, 512-expert MoE + shared expert)
#     logits[t+2] = lm_head(hyper_connection_mixer(x))  the head's own final mixer; the main model's lm_head
# The next draft step feeds x (the head's multi stream) back in. No PLE in the head; its attention here is plain
# full attention (no QSA indexer), which only matters for drafts past 2051 tokens of context.
HC_EXPERT_CHUNK = 64


def pack_hc(ck, source_dir, model_dir, expert_bits: int = 4, other_bits: int = 8, group_size: int = 64) -> Path:
    """Flash-Next mtp.* -> model_dir/mtp.safetensors: experts (512 routed + the shared one as expert 512) affine
    expert_bits, attention and fc_* affine other_bits, router fp16 [513, d], norms / hyper-connections fp16."""
    import torch

    out = {}

    def aff(name, w, bits):
        q, s_, b_ = mx.quantize(w, group_size=group_size, bits=bits)
        out[name + ".weight"], out[name + ".scales"], out[name + ".biases"] = q, s_.astype(mx.float16), \
            b_.astype(mx.float16)
        mx.eval(out[name + ".weight"], out[name + ".scales"], out[name + ".biases"])

    f16 = lambda n: mx.array(ck.get(n, torch.float32).numpy()).astype(mx.float16)
    for n in ("fc_embedding", "fc_hidden", "layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj",
              "layers.0.self_attn.v_proj", "layers.0.self_attn.o_proj"):
        aff(n, f16(f"mtp.{n}.weight"), other_bits)
    p = "mtp.layers.0.mlp."
    gu, dn = ck.get(p + "experts.gate_up_proj"), ck.get(p + "experts.down_proj")      # [E, 2f, d], [E, d, f]
    egs = group_size if gu.shape[-1] % group_size == 0 and dn.shape[-1] % group_size == 0 else 32
    sh_gu = torch.cat([ck.get(p + "shared_expert.gate_proj.weight"), ck.get(p + "shared_expert.up_proj.weight")])
    sh_dn = ck.get(p + "shared_expert.down_proj.weight")
    for name, w, wsh in (("experts.gate_up", gu, sh_gu), ("experts.down", dn, sh_dn)):
        parts = {t: [] for t in ("w", "s", "b")}
        for e0 in range(0, w.shape[0], HC_EXPERT_CHUNK):
            q, s_, b_ = mx.quantize(mx.array(w[e0 : e0 + HC_EXPERT_CHUNK].float().numpy()).astype(mx.float16),
                                    group_size=egs, bits=expert_bits)
            mx.eval(q, s_, b_)
            parts["w"].append(q), parts["s"].append(s_.astype(mx.float16)), parts["b"].append(b_.astype(mx.float16))
        q, s_, b_ = mx.quantize(mx.array(wsh.float().numpy()).astype(mx.float16)[None], group_size=egs,
                                bits=expert_bits)
        parts["w"].append(q), parts["s"].append(s_.astype(mx.float16)), parts["b"].append(b_.astype(mx.float16))
        for t, suf in (("w", ".weight"), ("s", ".scales"), ("b", ".biases")):
            out["layers.0.mlp." + name + suf] = mx.concatenate(parts[t])
            mx.eval(out["layers.0.mlp." + name + suf])
    del gu, dn
    out["layers.0.mlp.router.weight"] = mx.concatenate([f16(p + "gate.weight"), f16(p + "shared_expert_gate.weight")])
    # Checkpoint.get adds the zero-centred 1 to the (1 + w) norms
    for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "layers.0.self_attn.q_norm", "layers.0.self_attn.k_norm"):
        out[n + ".weight"] = f16(f"mtp.{n}.weight")
    for c in ("layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection", "hyper_connection_mixer"):
        for w in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
            if ck.has(f"mtp.{c}.{w}.weight"):
                out[f"{c}.{w}.weight"] = f16(f"mtp.{c}.{w}.weight")
    path = Path(model_dir) / MTP_FILE
    mx.save_safetensors(str(path), out, metadata=dict(kind="qwen4_exp", bits=str(expert_bits),
                                                      other_bits=str(other_bits), group_size=str(group_size),
                                                      expert_group_size=str(egs), source=str(source_dir)))
    return path


class HCMTPHead:
    """Flash-Next MTP head (see the comment above pack_hc). __call__ returns (lm_head input [1, T, d], multi stream
    [1, T, hc x d] for the next draft step)."""

    def __init__(self, model, path):
        W, meta = mx.load(str(path), return_metadata=True)
        self.gs, self.bits = int(meta.get("group_size", 64)), int(meta.get("bits", 4))
        self.egs = int(meta.get("expert_group_size", self.gs))
        ob = int(meta.get("other_bits", 8))
        self.m = model
        a = model.arch

        def q(*names):
            parts = [dict(w=W[n + ".weight"], s=W[n + ".scales"], b=W[n + ".biases"]) for n in names]
            return dict(gs=self.gs, bits=ob, **{t: mx.concatenate([p[t] for p in parts]) if len(parts) > 1
                                                else parts[0][t] for t in ("w", "s", "b")})

        p = "layers.0."
        self.fc_e, self.fc_h = q("fc_embedding"), q("fc_hidden")
        self.qkv = q(p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj")
        self.qkv_sizes = (2 * a.n_heads * a.head_dim, a.n_kv * a.head_dim)
        self.o = q(p + "self_attn.o_proj")
        e = p + "mlp.experts."
        self.gu = (W[e + "gate_up.weight"], W[e + "gate_up.scales"], W[e + "gate_up.biases"])
        self.dn = (W[e + "down.weight"], W[e + "down.scales"], W[e + "down.biases"])
        self.f = a.moe_intermediate
        self.router = W[p + "mlp.router.weight"].astype(mx.float32)
        f32 = lambda n: W[n + ".weight"].astype(mx.float32)
        self.n_e, self.n_h = f32("pre_fc_norm_embedding"), f32("pre_fc_norm_hidden")
        self.lyr = dict(q_norm=W[p + "self_attn.q_norm.weight"], k_norm=W[p + "self_attn.k_norm.weight"])
        hcw = lambda c: model._hc_weights(W, c + ".")
        self.hc_attn, self.hc_mlp = hcw(p + "attn_hyper_connection"), hcw(p + "mlp_hyper_connection")
        self.hc_final = hcw("hyper_connection_mixer")
        self.bytes = sum(v.nbytes for v in W.values())
        mx.eval([v for v in W.values()])

    def _moe(self, x):
        """x [N, d] float32 -> [N, d]: softmax top-k of the routed experts (renormalised) + the shared expert at
        sigmoid(gate), through gather_qmm over the affine experts."""
        a = self.m.arch
        E, k = a.n_routed, a.top_k
        logits = x @ self.router.T
        lr = logits[:, :E]
        idx = mx.argpartition(-lr, kth=k - 1, axis=-1)[:, :k]
        w = mx.take_along_axis(mx.softmax(lr, axis=-1), idx, axis=-1)
        if a.norm_topk_prob:
            w = w / w.sum(-1, keepdims=True)
        idx = mx.concatenate([idx.astype(mx.uint32), mx.full((x.shape[0], 1), E, mx.uint32)], axis=-1)
        w = mx.concatenate([w, mx.sigmoid(logits[:, E:])], axis=-1)
        xq = x.astype(mx.float16)[:, None, None, :]
        gu = mx.gather_qmm(xq, *self.gu, rhs_indices=idx, transpose=True, group_size=self.egs, bits=self.bits)
        g, u = gu[..., : self.f].astype(mx.float32), gu[..., self.f :].astype(mx.float32)
        hmid = (g * mx.sigmoid(g) * u).astype(mx.float16)
        yd = mx.gather_qmm(hmid, *self.dn, rhs_indices=idx, transpose=True, group_size=self.egs, bits=self.bits)
        return (yd[..., 0, :].astype(mx.float32) * w[..., None]).sum(-2)

    def __call__(self, tokens: mx.array, stream: mx.array, cache):
        from .model import qmm

        m, a = self.m, self.m.arch
        B, T = tokens.shape
        n, d, eps = m.hc, a.hidden, a.rms_eps
        s = mx.fast.rms_norm(stream.astype(mx.float32), self.n_h, eps)
        x = qmm(s.reshape(B, T, n, d).astype(mx.float16), self.fc_h).astype(mx.float32).reshape(B, T, n * d)
        e = qmm(mx.fast.rms_norm(m.embed_tokens(tokens), self.n_e, eps).astype(mx.float16), self.fc_e)
        x = x + mx.tile(e.astype(mx.float32), (1, 1, n))
        xin, hn16 = m._hc_read(self.hc_attn, x)
        y = qmm(xin.astype(mx.float16), self.qkv)
        n1, n2 = self.qkv_sizes
        o = m._gated_attention_core(self.lyr, y[..., :n1], y[..., n1 : n1 + n2], y[..., n1 + n2 :], cache, B, T)
        x = m._hc_write(self.hc_attn, x, hn16, qmm(o, self.o))
        xin, hn16 = m._hc_read(self.hc_mlp, x)
        x = m._hc_write(self.hc_mlp, x, hn16, self._moe(xin.reshape(B * T, d)).reshape(B, T, d))
        return m._hc_read(self.hc_final, x)[0], x
