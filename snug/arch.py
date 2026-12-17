"""Pluggable architecture layer.

An ``Arch`` describes a decoder-only checkpoint: tensor names, dimensions, which linears are
"experts" (LittleBit-NL coded) vs "other" (attention/router/embeddings, kept at 6-8 bits), and the
reference torch forward used for calibration / block fine-tuning / reference logits.

Implemented: Qwen3 (dense), Qwen3-MoE, Llama/Mistral/Qwen2 (dense, same block structure).
New architectures (e.g. hybrid Gated-DeltaNet + sparse attention MoE) plug in by subclassing
``Arch`` and registering a model_type in ``ARCHS`` (plus a runtime module in runtime/model.py).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class LinearSpec:
    name: str          # checkpoint tensor name (".weight")
    out_features: int
    in_features: int
    role: str          # "attn", "expert", "mlp", "router", "embed", "lm_head"
    expert: int = -1   # expert index for MoE experts
    proj: str = ""     # gate / up / down / q / k / v / o


class Arch:
    model_type = "base"

    def __init__(self, config: dict):
        self.config = config
        c = config
        self.hidden = c["hidden_size"]
        self.n_layers = c["num_hidden_layers"]
        self.vocab = c["vocab_size"]
        self.n_heads = c["num_attention_heads"]
        self.n_kv = c.get("num_key_value_heads", self.n_heads)
        self.head_dim = c.get("head_dim") or self.hidden // self.n_heads
        self.intermediate = c.get("intermediate_size", 0)
        self.rms_eps = c.get("rms_norm_eps", 1e-6)
        # transformers >= 5 writes RoPE settings as `rope_parameters` {rope_theta, rope_type, factor, ...}
        rp = c.get("rope_parameters") or {}
        self.rope_theta = float(c.get("rope_theta", rp.get("rope_theta", 10000.0)))
        self.rope_scaling = c.get("rope_scaling") or (rp if rp.get("rope_type", "default") != "default" else None)
        self.tie_embeddings = bool(c.get("tie_word_embeddings", False))
        self.attention_bias = bool(c.get("attention_bias", False))
        self.has_qk_norm = False
        self.n_experts = 0
        self.top_k = 0
        self.moe_intermediate = 0
        self.norm_topk_prob = True
        self.max_pos = c.get("max_position_embeddings", 4096)

    # ------------------------------------------------------------------ names
    def layer_prefix(self, i: int) -> str:
        return f"model.layers.{i}."

    embed_name = "model.embed_tokens.weight"
    final_norm_name = "model.norm.weight"

    @property
    def lm_head_name(self) -> str:
        return "lm_head.weight"

    def is_moe_layer(self, i: int) -> bool:
        return False

    @property
    def n_kv_layers(self) -> int:
        """Layers with a KV cache (hybrid models: only the full-attention ones)."""
        return self.n_layers

    @property
    def state_bytes(self) -> int:
        """Fixed-size recurrent state per sequence (linear-attention layers), bytes."""
        return 0

    def attn_specs(self, i: int) -> list[LinearSpec]:
        p = self.layer_prefix(i) + "self_attn."
        h, qd, kd = self.hidden, self.n_heads * self.head_dim, self.n_kv * self.head_dim
        return [
            LinearSpec(p + "q_proj.weight", qd, h, "attn", proj="q"),
            LinearSpec(p + "k_proj.weight", kd, h, "attn", proj="k"),
            LinearSpec(p + "v_proj.weight", kd, h, "attn", proj="v"),
            LinearSpec(p + "o_proj.weight", h, qd, "attn", proj="o"),
        ]

    def mlp_specs(self, i: int) -> list[LinearSpec]:
        p = self.layer_prefix(i) + "mlp."
        h, f = self.hidden, self.intermediate
        return [
            LinearSpec(p + "gate_proj.weight", f, h, "mlp", proj="gate"),
            LinearSpec(p + "up_proj.weight", f, h, "mlp", proj="up"),
            LinearSpec(p + "down_proj.weight", h, f, "mlp", proj="down"),
        ]

    def router_spec(self, i: int) -> LinearSpec | None:
        return None

    def mixer_stages(self, i: int) -> list[list[str]]:
        """Token-mixer projections that LittleBit-NL codes, as stages in compression order. Projections in one stage
        share their input (one Hessian, one input rotation); a later stage's input is produced inside the mixer from
        the earlier stages' outputs. [] = the mixer stays at other_bits affine."""
        return []

    def coded_mixer_params(self) -> int:
        sp = {i: {s.proj: s for s in self.attn_specs(i)} for i in range(self.n_layers)}
        return sum(sp[i][p].out_features * sp[i][p].in_features for i in range(self.n_layers)
                   for st in self.mixer_stages(i) for p in st)

    def expert_specs(self, i: int, e: int) -> list[LinearSpec]:
        return []

    def small_tensors(self, i: int) -> list[str]:
        """Norms / biases kept in fp16."""
        p = self.layer_prefix(i)
        names = [p + "input_layernorm.weight", p + "post_attention_layernorm.weight"]
        if self.has_qk_norm:
            names += [p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight"]
        if self.attention_bias:
            names += [p + f"self_attn.{x}_proj.bias" for x in ("q", "k", "v")]
        return names

    # ------------------------------------------------------------------ summary
    def param_counts(self) -> dict:
        h, V = self.hidden, self.vocab
        attn = sum(s.out_features * s.in_features for s in self.attn_specs(0)) * self.n_layers
        emb = V * h
        head = 0 if self.tie_embeddings else V * h
        expert_total, expert_active, dense_mlp, router = 0, 0, 0, 0
        for i in range(self.n_layers):
            if self.is_moe_layer(i):
                per = sum(s.out_features * s.in_features for s in self.expert_specs(i, 0))
                expert_total += per * self.n_experts
                expert_active += per * self.top_k
                rs = self.router_spec(i)
                router += rs.out_features * rs.in_features
                dense_mlp += self.shared_mlp_params(i)
            else:
                dense_mlp += sum(s.out_features * s.in_features for s in self.mlp_specs(i))
        total = attn + emb + head + expert_total + dense_mlp + router
        active = attn + emb + head + expert_active + dense_mlp + router
        return dict(attn=attn, embed=emb, lm_head=head, experts=expert_total, experts_active=expert_active,
                    dense_mlp=dense_mlp, router=router, total=total, active=active)

    def shared_mlp_params(self, i: int) -> int:
        return 0

    # ------------------------------------------------------------------ torch reference forward
    def load_layer(self, ck, i: int, device, dtype=torch.float32) -> dict:
        lw = {}
        for s in self.attn_specs(i):
            lw[s.proj] = ck.get(s.name, dtype, device)
        for n in self.small_tensors(i):
            if ck.has(n):
                lw[n.split(self.layer_prefix(i))[1]] = ck.get(n, dtype, device)
        if self.is_moe_layer(i):
            rs = self.router_spec(i)
            lw["router"] = ck.get(rs.name, dtype, device)
            for proj in ("gate", "up", "down"):
                ws = []
                for e in range(self.n_experts):
                    spec = [s for s in self.expert_specs(i, e) if s.proj == proj][0]
                    ws.append(ck.get(spec.name, dtype, device))
                lw["experts_" + proj] = torch.stack(ws)
        else:
            for s in self.mlp_specs(i):
                lw["mlp_" + s.proj] = ck.get(s.name, dtype, device)
        return lw

    def rope_inv_freq(self, device):
        d = self.head_dim
        inv = 1.0 / (self.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
        rs = self.rope_scaling
        if rs:
            rtype = rs.get("rope_type", rs.get("type"))
            if rtype == "linear":
                inv = inv / rs["factor"]
            elif rtype == "llama3":
                factor = rs["factor"]
                lo, hi = rs.get("low_freq_factor", 1.0), rs.get("high_freq_factor", 4.0)
                old = rs.get("original_max_position_embeddings", 8192)
                wl = 2 * math.pi / inv
                lo_wl, hi_wl = old / lo, old / hi
                smooth = (old / wl - lo) / (hi - lo)
                scaled = torch.where(wl > lo_wl, inv / factor, inv)
                mid = (1 - smooth) * inv / factor + smooth * inv
                is_mid = (wl <= lo_wl) & (wl >= hi_wl)
                inv = torch.where(is_mid, mid, scaled)
            elif rtype in (None, "default"):
                pass
            else:
                raise NotImplementedError(f"rope_scaling type {rtype} not supported")
        return inv.float().to(device)

    def rope_cos_sin(self, seq_len: int, device):
        inv = self.rope_inv_freq(device)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        fr = torch.outer(t, inv)
        emb = torch.cat([fr, fr], -1)
        return emb.cos(), emb.sin()

    @staticmethod
    def rms_norm(x, w, eps):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (xf * w.float()).to(x.dtype)

    @staticmethod
    def _rot_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], -1)

    def attention(self, lw: dict, x: torch.Tensor, cos, sin, wq=None, tap=None) -> torch.Tensor:
        """x: [B, T, h] normed input. wq optionally overrides the q/k/v/o weights (fake-quant). tap(proj, x_in, y)
        is only used by architectures whose mixer is coded (mixer_stages)."""
        W = wq or lw
        B, T, _ = x.shape
        q = x @ W["q"].T
        k = x @ W["k"].T
        v = x @ W["v"].T
        if self.attention_bias:
            q = q + lw["self_attn.q_proj.bias"]
            k = k + lw["self_attn.k_proj.bias"]
            v = v + lw["self_attn.v_proj.bias"]
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_kv, self.head_dim)
        v = v.view(B, T, self.n_kv, self.head_dim)
        if self.has_qk_norm:
            q = self.rms_norm(q, lw["self_attn.q_norm.weight"], self.rms_eps)
            k = self.rms_norm(k, lw["self_attn.k_norm.weight"], self.rms_eps)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        c, s = cos[:T].to(q.dtype), sin[:T].to(q.dtype)
        q = q * c + self._rot_half(q) * s
        k = k * c + self._rot_half(k) * s
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return o @ W["o"].T

    def dense_mlp(self, lw: dict, x: torch.Tensor) -> torch.Tensor:
        return (F.silu(x @ lw["mlp_gate"].T) * (x @ lw["mlp_up"].T)) @ lw["mlp_down"].T

    # ------------------------------------------------------------------ residual-stream hooks
    # Pre-norm blocks (all architectures before Flash-Next): the stream is [.., hidden]; the mixer reads
    # rms_norm(x, input_layernorm), the MLP reads rms_norm(h, post_attention_layernorm), both add back. Flash-Next's
    # hyper-connections widen the stream to hc_count x hidden and replace the norms with learned mixes.
    @property
    def stream_dim(self) -> int:
        return self.hidden

    def embed_stream(self, e: torch.Tensor) -> torch.Tensor:
        """Token embeddings [.., hidden] -> block-0 residual stream [.., stream_dim]."""
        return e

    def pre_block(self, lw: dict, x: torch.Tensor, ids=None) -> torch.Tensor:
        """Anything added to the stream before the block (Flash-Next: per-layer n-gram embeddings; needs the token
        ids [B, T])."""
        return x

    def pre_block_keys(self, lw: dict) -> list[str]:
        """The lw entries pre_block uses ([] = it is a no-op for this layer)."""
        return []

    def int_tensors(self, i: int) -> list[str]:
        """Integer checkpoint buffers of layer i that are packed unchanged."""
        return []

    def int_lw_keys(self, i: int) -> dict:
        """{checkpoint name: lw key} for int_tensors(i)."""
        return {}

    def external_lw(self, ck, i: int) -> dict:
        """lw entries read from the original checkpoint at run time, not packed (Flash-Next: the n-gram table)."""
        return {}

    def mixer_input(self, lw: dict, x: torch.Tensor) -> torch.Tensor:
        return self.rms_norm(x, lw["input_layernorm.weight"], self.rms_eps)

    def mixer_residual(self, lw: dict, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x + y

    def mlp_input(self, lw: dict, h: torch.Tensor) -> torch.Tensor:
        return self.rms_norm(h, lw["post_attention_layernorm.weight"], self.rms_eps)

    def mlp_residual(self, lw: dict, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return h + y

    def final_names(self) -> dict:
        """Top-level tensors that turn the last stream into the lm_head input: {key: checkpoint name}."""
        return {"norm": self.final_norm_name}

    def final_weights(self, ck, device, dtype=torch.float32) -> dict:
        return {k: ck.get(n, dtype, device) for k, n in self.final_names().items()}

    def final_hidden(self, fw: dict, x: torch.Tensor) -> torch.Tensor:
        return self.rms_norm(x, fw["norm"], self.rms_eps)

    @property
    def n_route_cols(self) -> int:
        """Columns of the routing table (route / moe): top_k, plus always-on shared experts."""
        return self.top_k

    def route_logits(self, logits: torch.Tensor):
        """Router logits [N, E] float32 -> (indices [N, n_route_cols], weights [N, n_route_cols] float32)."""
        probs = torch.softmax(logits, dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            w = w / w.sum(-1, keepdim=True)
        return idx, w

    def route(self, lw: dict, x2d: torch.Tensor):
        """Router: returns (indices [N,c], weights [N,c] float32), c = n_route_cols."""
        return self.route_logits(x2d.float() @ lw["router"].float().T)

    def moe(self, lw: dict, x2d: torch.Tensor, expert_fn=None, routing=None) -> torch.Tensor:
        """Sparse MoE on x2d [N, h]. expert_fn(e, xe) -> output [n_e, h] (defaults to original weights)."""
        idx, w = routing if routing is not None else self.route(lw, x2d)
        N = x2d.shape[0]
        out = torch.zeros(N, self.hidden, device=x2d.device, dtype=torch.float32)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.n_experts).tolist()
        tok = order // idx.shape[1]
        wflat = w.reshape(-1)[order]
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            t_e = tok[start : start + c]
            xe = x2d[t_e]
            if expert_fn is None:   # .float(): expert weights may be kept in bf16 (Flash-Next)
                g_, u_, d_ = (lw[f"experts_{p}"][e].float() for p in ("gate", "up", "down"))
                ye = (F.silu(xe @ g_.T) * (xe @ u_.T)) @ d_.T
            else:
                ye = expert_fn(e, xe)
            out.index_add_(0, t_e, (ye.float() * wflat[start : start + c, None]))
            start += c
        return out.to(x2d.dtype)

    def block_forward(self, lw: dict, x: torch.Tensor, cos, sin, attn_w=None, mlp_fn=None, ids=None):
        """Full decoder block on the stream x [B, T, stream_dim]. mlp_fn(h2d) overrides the MLP/MoE. ids [B, T]:
        token ids, needed by blocks with pre_block inputs (Flash-Next's n-gram layer)."""
        x = self.pre_block(lw, x, ids)
        h = self.mixer_residual(lw, x, self.attention(lw, self.mixer_input(lw, x), cos, sin, attn_w))
        hn2 = self.mlp_input(lw, h)
        B, T, D = hn2.shape
        if mlp_fn is not None:
            y = mlp_fn(hn2.reshape(B * T, D)).reshape(B, T, D)
        elif "router" in lw:
            y = self.moe(lw, hn2.reshape(B * T, D)).reshape(B, T, D)
        else:
            y = self.dense_mlp(lw, hn2)
        return self.mlp_residual(lw, h, y)


class LlamaArch(Arch):
    model_type = "llama"


class Qwen2Arch(Arch):
    model_type = "qwen2"

    def __init__(self, config):
        super().__init__(config)
        self.attention_bias = True


class Qwen3Arch(Arch):
    model_type = "qwen3"

    def __init__(self, config):
        super().__init__(config)
        self.has_qk_norm = True


class Qwen3MoeArch(Qwen3Arch):
    model_type = "qwen3_moe"

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.n_experts = c["num_experts"]
        self.top_k = c["num_experts_per_tok"]
        self.moe_intermediate = c["moe_intermediate_size"]
        self.norm_topk_prob = bool(c.get("norm_topk_prob", True))
        self.mlp_only_layers = set(c.get("mlp_only_layers", []) or [])
        self.sparse_step = c.get("decoder_sparse_step", 1) or 1

    def is_moe_layer(self, i: int) -> bool:
        return (i not in self.mlp_only_layers) and self.n_experts > 0 and (i + 1) % self.sparse_step == 0

    def router_spec(self, i: int) -> LinearSpec:
        return LinearSpec(self.layer_prefix(i) + "mlp.gate.weight", self.n_experts, self.hidden, "router")

    def expert_specs(self, i: int, e: int) -> list[LinearSpec]:
        p = self.layer_prefix(i) + f"mlp.experts.{e}."
        h, f = self.hidden, self.moe_intermediate
        return [
            LinearSpec(p + "gate_proj.weight", f, h, "expert", e, "gate"),
            LinearSpec(p + "up_proj.weight", f, h, "expert", e, "up"),
            LinearSpec(p + "down_proj.weight", h, f, "expert", e, "down"),
        ]


# ----------------------------------------------------------------------------- Qwen3.5 (hybrid Gated DeltaNet)

def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunk_gated_delta(q, k, v, g, beta, chunk: int = 64, state=None):
    """Gated delta rule over a whole sequence, chunked (same math as transformers' torch_chunk_gated_delta_rule).

    q, k [B, T, H, Dk] (L2-normalised, already repeated to the value heads; q NOT yet scaled), v [B, T, H, Dv],
    g (log decay, <= 0) and beta [B, T, H]; state [B, H, Dk, Dv] or None.
    Recurrence per token: S <- exp(g) S;  S <- S + k (beta (v - S^T k))^T;  o = S^T (q / sqrt(Dk)).
    Returns (o [B, T, H, Dv] float32, final state [B, H, Dk, Dv]).
    """
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q, k, v, beta, g = [x.transpose(1, 2).float().contiguous() for x in (q, k, v, beta, g)]
    q = q * Dk ** -0.5
    pad = (chunk - T % chunk) % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n = (T + pad) // chunk
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(B, H, n, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(B, H, n, chunk).cumsum(-1)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * decay
    intra = (q @ k.transpose(-1, -2)) * decay
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, k_beta * g.exp()[..., None], upper=False, unitriangular=True)
    S = torch.zeros(B, H, Dk, Dv, device=q.device) if state is None else state.float()
    out = torch.empty_like(new_v)
    qd = q * g.exp()[..., None]
    kd = k * (g[..., -1:] - g).exp()[..., None]
    cd = g[..., -1].exp()[..., None, None]
    for i in range(n):
        vn = new_v[:, :, i] - k_cum[:, :, i] @ S
        out[:, :, i] = qd[:, :, i] @ S + intra[:, :, i] @ vn
        S = S * cd[:, :, i] + kd[:, :, i].transpose(-1, -2) @ vn
    out = out.reshape(B, H, n * chunk, Dv)[:, :, :T].transpose(1, 2)
    return out, S


class Qwen35Arch(Qwen3Arch):
    """Qwen3.5 / Qwen3.8 dense text model (``qwen3_5_text``; also the ``qwen3_5`` multimodal wrapper, text part only).

    Hybrid blocks: ``layer_types[i]`` is "linear_attention" (Gated DeltaNet: in_proj_qkv -> causal depthwise conv
    + SiLU -> L2-normed q/k gated delta rule with per-head decay exp(g), g = -exp(A_log) softplus(a + dt_bias),
    beta = sigmoid(b) -> gated RMSNorm (x norm(o) silu(z)) -> out_proj) or "full_attention" (q_proj gives q and a
    sigmoid output gate per head, q/k RMSNorm, RoPE on the first ``rotary_dim`` dims only, GQA). The decoder
    RMSNorms are zero-centred (scale 1 + w); ``Checkpoint`` adds the 1 when it reads them (``zero_centered``), so
    every consumer sees plain RMSNorm weights. The DeltaNet's own gated norm is a plain one. Vision tower and MTP
    head are not used.
    """

    model_type = "qwen3_5_text"

    def __init__(self, config):
        self.wrapped = "text_config" in config
        c = dict(config["text_config"]) if self.wrapped else dict(config)
        super().__init__(c)
        rp = c.get("rope_parameters") or {}
        rtype = rp.get("rope_type", rp.get("type", "default"))
        if rtype not in (None, "default"):
            raise NotImplementedError(f"qwen3_5 rope type {rtype!r}")
        self.rope_theta = float(rp.get("rope_theta", c.get("rope_theta", 1e7)))
        self.rope_scaling = None
        self.rotary_dim = int(self.head_dim * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        fi = c.get("full_attention_interval", 4)
        self.layer_types = list(c.get("layer_types") or ["full_attention" if (i + 1) % fi == 0 else "linear_attention"
                                                         for i in range(self.n_layers)])
        self.lin_nk, self.lin_nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.lin_dk, self.lin_dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.conv_kernel = c.get("linear_conv_kernel_dim", 4)
        self.gate_act = c.get("output_gate_type") or "silu"   # DeltaNet gated-norm activation (Flash-Next: sigmoid)
        self.key_dim, self.value_dim = self.lin_nk * self.lin_dk, self.lin_nv * self.lin_dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self._pre = "model.language_model." if self.wrapped else "model."
        self.embed_name = self._pre + "embed_tokens.weight"
        self.final_norm_name = self._pre + "norm.weight"

    ZERO_CENTERED = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                     "self_attn.k_norm.weight")

    def zero_centered(self, name: str) -> bool:
        """Checkpoint tensors stored as w with the model using (1 + w)."""
        if name == self.final_norm_name or name in ("mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight",
                                                    "mtp.pre_fc_norm_hidden.weight"):
            return True
        return (name.startswith(self._pre + "layers.") or name.startswith("mtp.layers.")) and \
            name.endswith(self.ZERO_CENTERED)

    def layer_prefix(self, i: int) -> str:
        return f"{self._pre}layers.{i}."

    def is_linear(self, i: int) -> bool:
        return self.layer_types[i] == "linear_attention"

    @property
    def n_kv_layers(self) -> int:
        return sum(not self.is_linear(i) for i in range(self.n_layers))

    @property
    def state_bytes(self) -> int:
        """Per-sequence recurrent state (fp32 delta-rule state + conv tail) of all DeltaNet layers."""
        per = self.lin_nv * self.lin_dk * self.lin_dv * 4 + (self.conv_kernel - 1) * self.conv_dim * 2
        return per * (self.n_layers - self.n_kv_layers)

    def attn_specs(self, i: int) -> list[LinearSpec]:
        h = self.hidden
        if self.is_linear(i):
            p = self.layer_prefix(i) + "linear_attn."
            return [
                LinearSpec(p + "in_proj_qkv.weight", self.conv_dim, h, "attn", proj="qkv"),
                LinearSpec(p + "in_proj_z.weight", self.value_dim, h, "attn", proj="z"),
                LinearSpec(p + "out_proj.weight", h, self.value_dim, "attn", proj="out"),
            ]
        p = self.layer_prefix(i) + "self_attn."
        qd, kd = self.n_heads * self.head_dim, self.n_kv * self.head_dim
        return [
            LinearSpec(p + "q_proj.weight", 2 * qd, h, "attn", proj="q"),   # q and output gate, interleaved per head
            LinearSpec(p + "k_proj.weight", kd, h, "attn", proj="k"),
            LinearSpec(p + "v_proj.weight", kd, h, "attn", proj="v"),
            LinearSpec(p + "o_proj.weight", h, qd, "attn", proj="o"),
        ]

    def small_tensors(self, i: int) -> list[str]:
        """Kept in fp16: norms, and for DeltaNet layers the decay/beta parameters, conv taps and the tiny b/a
        projections (num_v_heads rows each)."""
        p = self.layer_prefix(i)
        names = [p + "input_layernorm.weight", p + "post_attention_layernorm.weight"]
        if self.is_linear(i):
            names += [p + "linear_attn." + x for x in ("A_log", "dt_bias", "conv1d.weight", "norm.weight",
                                                         "in_proj_b.weight", "in_proj_a.weight")]
        else:
            names += [p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight"]
        return names

    def param_counts(self) -> dict:
        h, V, f = self.hidden, self.vocab, self.intermediate
        attn = sum(s.out_features * s.in_features for i in range(self.n_layers) for s in self.attn_specs(i))
        lin = self.n_layers - self.n_kv_layers
        attn += lin * (2 * self.lin_nv * h + self.conv_dim * self.conv_kernel)
        emb, head = V * h, (0 if self.tie_embeddings else V * h)
        mlp = self.n_layers * 3 * h * f
        total = attn + emb + head + mlp
        return dict(attn=attn, embed=emb, lm_head=head, experts=0, experts_active=0, dense_mlp=mlp, router=0,
                    total=total, active=total)

    def rope_cos_sin(self, seq_len: int, device):
        """cos/sin [T, rotary_dim]. Text-only positions are equal on Qwen3.5's three M-RoPE axes, which makes the
        interleaved M-RoPE layout identical to plain RoPE over the first rotary_dim dims."""
        d = self.rotary_dim
        inv = 1.0 / (self.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d))
        fr = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv)
        emb = torch.cat([fr, fr], -1)
        return emb.cos(), emb.sin()

    def mixer_stages(self, i: int) -> list[list[str]]:
        return [["qkv", "z"], ["out"]] if self.is_linear(i) else [["q", "k", "v"], ["o"]]

    @staticmethod
    def _lin(W, proj, x, tap):
        y = x @ W[proj].T
        if tap is not None:
            tap(proj, x, y)
        return y

    def attention(self, lw: dict, x: torch.Tensor, cos, sin, wq=None, tap=None) -> torch.Tensor:
        """tap(proj, x_in, y_out) is called after every coded projection (Hessian capture, gradient hooks)."""
        if "linear_attn.A_log" in lw:
            return self.deltanet(lw, x, wq, tap=tap)
        return self.gated_attention(lw, x, cos, sin, wq, tap=tap)

    def gated_attention(self, lw, x, cos, sin, wq=None, tap=None, attn_mask=None):
        """attn_mask: optional bool [B, 1, T, T] (True = attend; must include causality) instead of plain causal."""
        W = wq or lw
        B, T, _ = x.shape
        H, KV, hd, rd = self.n_heads, self.n_kv, self.head_dim, self.rotary_dim
        qg = self._lin(W, "q", x, tap).view(B, T, H, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(B, T, H * hd)
        k = self._lin(W, "k", x, tap).view(B, T, KV, hd)
        v = self._lin(W, "v", x, tap).view(B, T, KV, hd)
        q = self.rms_norm(q, lw["self_attn.q_norm.weight"], self.rms_eps).transpose(1, 2)
        k = self.rms_norm(k, lw["self_attn.k_norm.weight"], self.rms_eps).transpose(1, 2)
        v = v.transpose(1, 2)
        c, s = cos[:T].to(q.dtype), sin[:T].to(q.dtype)
        q = torch.cat([q[..., :rd] * c + self._rot_half(q[..., :rd]) * s, q[..., rd:]], -1)
        k = torch.cat([k[..., :rd] * c + self._rot_half(k[..., :rd]) * s, k[..., rd:]], -1)
        if H // KV > 1:
            k = k.repeat_interleave(H // KV, dim=1)
            v = v.repeat_interleave(H // KV, dim=1)
        if attn_mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).reshape(B, T, H * hd) * torch.sigmoid(gate)
        return self._lin(W, "o", o, tap)

    def deltanet(self, lw, x, wq=None, state=None, return_state=False, tap=None):
        W = wq or lw
        B, T, _ = x.shape
        nk, nv, dk, dv = self.lin_nk, self.lin_nv, self.lin_dk, self.lin_dv
        qkv = self._lin(W, "qkv", x, tap)
        z = self._lin(W, "z", x, tap).view(B, T, nv, dv)
        b = x @ lw["linear_attn.in_proj_b.weight"].T
        a = x @ lw["linear_attn.in_proj_a.weight"].T
        cw = lw["linear_attn.conv1d.weight"]
        qkv = F.silu(F.conv1d(qkv.transpose(1, 2), cw.to(qkv.dtype), padding=self.conv_kernel - 1,
                              groups=self.conv_dim)[..., :T]).transpose(1, 2)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.value_dim], -1)
        q = l2norm(q.reshape(B, T, nk, dk).float())
        k = l2norm(k.reshape(B, T, nk, dk).float())
        if nv // nk > 1:   # value head j reads key head j // (nv / nk)
            q = q.repeat_interleave(nv // nk, dim=2)
            k = k.repeat_interleave(nv // nk, dim=2)
        beta = torch.sigmoid(b.float())
        g = -lw["linear_attn.A_log"].float().exp() * F.softplus(a.float() + lw["linear_attn.dt_bias"].float())
        o, S = chunk_gated_delta(q, k, v.reshape(B, T, nv, dv), g, beta, state=state)
        zf = z.float()
        o = self.rms_norm(o, lw["linear_attn.norm.weight"], self.rms_eps) * \
            (torch.sigmoid(zf) if self.gate_act == "sigmoid" else F.silu(zf))
        y = self._lin(W, "out", o.reshape(B, T, self.value_dim).to(x.dtype), tap)
        return (y, S) if return_state else y


# ----------------------------------------------------------------------------- Qwen3.8-Flash-Next (qwen4_exp)

class NgramTable:
    """One PLE layer's hashed n-gram embedding table, read by row straight from the checkpoint with memmaps (Flash-Next:
    ~320M x 160 bf16 = 102 GB in 128 equal row shards, ``ngram_embedding.shard_{i}.weight``, concatenated in numeric
    order as transformers' loader does)."""

    def __init__(self, ck, prefix: str):
        shard = prefix + "ngram_embedding.shard_"
        n = sum(1 for k in ck.keys() if k.startswith(shard))
        if n:
            self.parts = [ck.memmap(f"{shard}{i}.weight") for i in range(n)]
        else:
            self.parts = [ck.memmap(prefix + "ngram_embedding.weight")]
        self.dim = self.parts[0].shape[1]
        # torch.chunk split: equal shards except a shorter last one
        self.starts = np.cumsum([0] + [p.shape[0] for p in self.parts])

    # The table doesn't fit in RAM, so rows are random SSD page reads. One thread waits on one read at a time
    # (Flash-Next, 2048 tokens x 16 rows: 4.1 s); spread over threads the SSD serves them in parallel (0.31 s at 32,
    # 0.35 s at 16, slower again at 64). 0 or 1 = single-threaded.
    THREADS = 24
    _pool = None

    def lookup_np(self, rows: np.ndarray) -> np.ndarray:
        """rows: int64 global row ids [...] -> float32 numpy [..., dim]."""
        rows = np.asarray(rows)
        flat = rows.reshape(-1)
        if flat.size and (flat.min() < 0 or flat.max() >= self.starts[-1]):
            raise IndexError("n-gram row out of range")
        n = min(self.THREADS, flat.size)
        if n > 1:
            if NgramTable._pool is None:
                from concurrent.futures import ThreadPoolExecutor
                NgramTable._pool = ThreadPoolExecutor(self.THREADS, thread_name_prefix="ngram")
            parts = np.array_split(flat, n)
            outs = list(NgramTable._pool.map(self._lookup_flat, parts))
            return np.concatenate(outs).reshape(*rows.shape, self.dim)
        return self._lookup_flat(flat).reshape(*rows.shape, self.dim)

    def _lookup_flat(self, flat: np.ndarray) -> np.ndarray:
        sh = np.searchsorted(self.starts, flat, side="right") - 1
        out = np.empty((flat.size, self.dim), self.parts[0].dtype)
        for s in np.unique(sh):
            m = sh == s
            out[m] = self.parts[int(s)][flat[m] - self.starts[s]]
        if out.dtype == np.uint16:   # bf16 bit patterns
            out = (out.astype(np.uint32) << 16).view(np.float32)
        return out.astype(np.float32, copy=False)

    def lookup(self, rows: torch.Tensor) -> torch.Tensor:
        """rows: int64 global row ids [...] -> float32 [..., dim] on the CPU."""
        return torch.from_numpy(self.lookup_np(rows.cpu().numpy()))

    def lookup_range(self, s: int, e: int) -> np.ndarray:
        """Rows s..e-1 as float32 [e - s, dim], read sequentially (for converting the whole table)."""
        out = []
        for i, p in enumerate(self.parts):
            a, b = max(s, int(self.starts[i])), min(e, int(self.starts[i + 1]))
            if a < b:
                out.append(np.asarray(p[a - self.starts[i] : b - self.starts[i]]))
        x = np.concatenate(out)
        if x.dtype == np.uint16:
            x = (x.astype(np.uint32) << 16).view(np.float32)
        return x.astype(np.float32, copy=False)


class NgramTableAffine(NgramTable):
    """The same table from an MLX affine pack (``...ngram_embedding.shards.{i}.weight / .scales / .biases``), so that a
    compression doesn't need the original's table: 38 GB of Qwen4-35B-A3B's 114. Link the pack's table file into the
    checkpoint folder as ``FILE``; it is then used instead of the original's shards."""

    FILE = "ngram_table.safetensors"

    def __init__(self, path, dim: int):
        import re
        import struct

        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        mm = np.memmap(path, np.uint8, "r")
        parts = {}
        for k, v in hdr.items():
            m = re.search(r"ngram_embedding\.shards?[._](\d+)\.(weight|scales|biases)$", k)
            if m:
                a, b = v["data_offsets"]
                dt = {"U32": "<u4", "BF16": "<u2"}[v["dtype"]]
                parts.setdefault(int(m[1]), {})[m[2]] = mm[8 + n + a:8 + n + b].view(dt).reshape(v["shape"])
        if not parts or sorted(parts) != list(range(len(parts))):
            raise ValueError(f"{path}: no complete affine n-gram table")
        self.q = [parts[i] for i in range(len(parts))]
        self.parts = [q["weight"] for q in self.q]
        self.starts = np.cumsum([0] + [w.shape[0] for w in self.parts])
        words = self.parts[0].shape[1]
        self.dim, self.bits = dim, words * 32 // dim       # (the files don't name their rate: the row's length does)
        if self.bits not in (2, 4, 8) or dim % self.q[0]["scales"].shape[1]:
            raise ValueError(f"{path}: rows of {words} words are not {dim} values in 2, 4 or 8 bits")

    def _rows(self, s: int, idx) -> np.ndarray:
        q, f = self.q[s], lambda x: (np.asarray(x).astype(np.uint32) << 16).view(np.float32)
        w, sc, bi = np.asarray(q["weight"][idx]), f(q["scales"][idx]), f(q["biases"][idx])
        sh = np.arange(0, 32, self.bits, dtype=np.uint32)
        v = ((w[..., None] >> sh) & np.uint32((1 << self.bits) - 1)).reshape(len(w), -1).astype(np.float32)
        g = self.dim // sc.shape[1]
        return v * np.repeat(sc, g, 1) + np.repeat(bi, g, 1)

    def _lookup_flat(self, flat: np.ndarray) -> np.ndarray:
        sh = np.searchsorted(self.starts, flat, side="right") - 1
        out = np.empty((flat.size, self.dim), np.float32)
        for s in np.unique(sh):
            m = sh == s
            out[m] = self._rows(int(s), flat[m] - self.starts[s])
        return out

    def lookup_range(self, s: int, e: int) -> np.ndarray:
        return self._lookup_flat(np.arange(s, e))


class Qwen4ExpArch(Qwen35Arch):
    """Qwen3.8-Flash-Next text model (``qwen4_exp`` multimodal wrapper, text part only; also ``qwen4_exp_text``).

    Same Gated DeltaNet / gated attention mixers as Qwen3.5 (DeltaNet output gate: ``output_gate_type``, sigmoid
    here), plus:
    - **hyper-connections**: the residual stream is hc_count copies of the hidden state ([.., hc x h], the embedding
      repeated). Before each mixer and each MoE a learned mix reads one hidden-size input from the grouped-RMS-normed
      streams, and the output is injected back into every stream with per-token weights 2 sigmoid(.). There are no
      decoder RMSNorms; the final hyper_connection_mixer (no injection) produces the lm_head input.
    - **QSA indexer** in the attention layers: each query attends only to the top budget/ratio blocks of `ratio` keys
      (scored by a small indexer) plus the incomplete tail. A no-op for sequences of <= budget + ratio - 1 tokens
      (2051 here), so calibration at <= 2048 tokens never needs it.
    - **PLE**: before block ple_layer_ids - 1 (block 1), hashed 2-/3-gram embeddings (16 heads x 160 from a ~102 GB
      table on SSD) gate a value into every stream, plus a dilated causal depthwise conv.
    - **MoE** with 512 routed experts (top 10, softmax, renormalised) and a shared expert of the same width with a
      per-token sigmoid gate. The shared expert is handled as expert ``n_routed`` (always routed, weight = its gate),
      so it is coded and allocated like the others; ``router`` is [n_routed + 1, h] (the gate row last).
    The (1 + w) RMSNorms (hc, q/k, indexer, PLE, MTP pre-fc) are zero-centred in the checkpoint; Checkpoint adds the
    1. The DeltaNet gated norm is plain. Vision tower and MTP head are not used.
    """

    model_type = "qwen4_exp_text"

    def __init__(self, config):
        super().__init__(config)
        c = dict(config["text_config"]) if self.wrapped else dict(config)
        self.layer_types = ["full_attention" if t == "indexed_attention" else t for t in self.layer_types]
        self.n_routed = c["num_experts"]
        self.n_experts = self.n_routed + 1          # + the shared expert (coded as expert n_routed)
        self.top_k = c["num_experts_per_tok"]
        self.moe_intermediate = c["moe_intermediate_size"]
        if c.get("shared_expert_intermediate_size", self.moe_intermediate) != self.moe_intermediate:
            raise NotImplementedError("shared expert width != routed expert width")
        self.norm_topk_prob = bool(c.get("norm_topk_prob", True))
        self.hc = int(c["hc_count"])
        self.hc_rank = int(c["hc_lowrank"])
        self.ple_layers = {l - 1: j for j, l in enumerate(sorted(set(c.get("ple_layer_ids") or [])))}
        self.ple_dim = c.get("ple_embed_dim") or self.hidden
        self.ple_conv_kernel = c.get("ple_conv_kernel_size", 4)
        self.ngram_size = c.get("ngram_size", 3)
        self.heads_per_ngram = c.get("heads_per_ngram", 8)
        self.ngram_vocab_base = c.get("ngram_vocab_size_base", 0)
        eos = c.get("eos_token_id")
        self.eos = int(eos[0] if isinstance(eos, list) else eos)
        self.idx_heads, self.idx_dim = c.get("indexer_n_heads"), c.get("indexer_head_dim")
        self.idx_budget, self.idx_ratio = c.get("indexer_budget"), c.get("indexer_compress_ratio")
        self.final_norm_name = None
        self._tables = {}

    ZC_SUFFIX = ("hc_norm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight", "indexer.q_layernorm.weight",
                 "indexer.k_layernorm.weight", "ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight",
                 "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")

    def zero_centered(self, name: str) -> bool:
        return name.endswith(self.ZC_SUFFIX)

    def is_moe_layer(self, i: int) -> bool:
        return True

    @property
    def stream_dim(self) -> int:
        return self.hc * self.hidden

    HC = ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight")

    def small_tensors(self, i: int) -> list[str]:
        p = self.layer_prefix(i)
        names = [p + f"{m}.{w}" for m in ("attn_hyper_connection", "mlp_hyper_connection") for w in self.HC]
        if self.is_linear(i):
            names += [p + "linear_attn." + x for x in ("A_log", "dt_bias", "conv1d.weight", "norm.weight",
                                                         "in_proj_b.weight", "in_proj_a.weight")]
        else:
            names += [p + "self_attn." + x for x in ("q_norm.weight", "k_norm.weight", "indexer.index_qk_proj.weight",
                                                       "indexer.q_layernorm.weight", "indexer.k_layernorm.weight")]
        if i in self.ple_layers:
            names += [p + "ple." + x for x in ("conv1d.weight", "key_proj.weight", "value_proj.weight",
                                                "norm_key.weight", "norm_query.weight", "norm_conv.weight")]
        return names

    def int_tensors(self, i: int) -> list[str]:
        """int64 buffers kept as they are (the n-gram hash constants of the PLE layer)."""
        if i not in self.ple_layers:
            return []
        e = self.layer_prefix(i) + "ple.ple_embedding."
        return [e + x for x in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]

    def int_lw_keys(self, i: int) -> dict:
        return dict(zip(self.int_tensors(i), ("ple.mult", "ple.sizes", "ple.offsets")))

    def external_lw(self, ck, i: int) -> dict:
        return {"ple.table": self.ngram_table(ck, i)} if i in self.ple_layers else {}

    def router_spec(self, i: int) -> LinearSpec:
        """The packed router: the routed experts' rows, then the shared expert's gate row."""
        return LinearSpec(self.layer_prefix(i) + "mlp.gate.weight", self.n_experts, self.hidden, "router")

    def expert_specs(self, i: int, e: int) -> list[LinearSpec]:
        p = self.layer_prefix(i) + ("mlp.shared_expert." if e == self.n_routed else f"mlp.experts.{e}.")
        h, f = self.hidden, self.moe_intermediate
        return [LinearSpec(p + "gate_proj.weight", f, h, "expert", e, "gate"),
                LinearSpec(p + "up_proj.weight", f, h, "expert", e, "up"),
                LinearSpec(p + "down_proj.weight", h, f, "expert", e, "down")]

    def ngram_table(self, ck, i: int) -> NgramTable:
        key = (str(ck.dir), i)
        if key not in self._tables:
            own = ck.dir / NgramTableAffine.FILE
            self._tables[key] = NgramTableAffine(own, self.ple_dim // ((self.ngram_size - 1) * self.heads_per_ngram)) if own.exists() else \
                NgramTable(ck, self.layer_prefix(i) + "ple.ple_embedding.")
        return self._tables[key]

    def expert_weights(self, ck, i: int):
        """(gate [E+1, f, h], up [E+1, f, h], down [E+1, h, f]) as stored (bf16, CPU), shared expert last. Reads the
        fused [E, 2f, h] / [E, h, f] checkpoint tensors (gate rows first) or per-expert ones."""
        p, f = self.layer_prefix(i) + "mlp.", self.moe_intermediate
        if ck.has(p + "experts.gate_up_proj"):
            gu = ck.get(p + "experts.gate_up_proj")
            gate, up = gu[:, :f], gu[:, f:]
            down = ck.get(p + "experts.down_proj")
        else:
            gate, up, down = (torch.stack([ck.get(f"{p}experts.{e}.{x}_proj.weight") for e in range(self.n_routed)])
                              for x in ("gate", "up", "down"))
        sh = [ck.get(f"{p}shared_expert.{x}_proj.weight") for x in ("gate", "up", "down")]
        return tuple(torch.cat([w, s[None].to(w.dtype)]) for w, s in zip((gate, up, down), sh))

    def load_layer(self, ck, i: int, device, dtype=torch.float32) -> dict:
        p = self.layer_prefix(i)
        lw = {}
        for s in self.attn_specs(i):
            lw[s.proj] = ck.get(s.name, dtype, device)
        for n in self.small_tensors(i):
            lw[n[len(p):]] = ck.get(n, dtype, device)
        for n, key in self.int_lw_keys(i).items():
            lw[key] = ck.get(n).long()
        lw.update(self.external_lw(ck, i))
        lw["router"] = torch.cat([ck.get(p + "mlp.gate.weight", dtype),
                                  ck.get(p + "mlp.shared_expert_gate.weight", dtype)]).to(device)
        for key, w in zip(("experts_gate", "experts_up", "experts_down"), self.expert_weights(ck, i)):
            # 16-bit checkpoints keep their experts in that format (exact; users call .float() per expert): 5 GB per
            # Flash-Next layer instead of 10
            lw[key] = w.to(device=device, dtype=w.dtype if w.dtype in (torch.bfloat16, torch.float16) else dtype)
        return lw

    def param_counts(self) -> dict:
        h, V, f, L = self.hidden, self.vocab, self.moe_intermediate, self.n_layers
        sd = self.stream_dim
        attn = sum(s.out_features * s.in_features for i in range(L) for s in self.attn_specs(i))
        lin = L - self.n_kv_layers
        attn += lin * (2 * self.lin_nv * h + self.conv_dim * self.conv_kernel)
        attn += self.n_kv_layers * (self.idx_heads + 1) * self.idx_dim * h if self.idx_heads else 0
        hc = L * 2 * (2 * sd * self.hc_rank + sd * self.hc) + 2 * sd * self.hc_rank
        ple = len(self.ple_layers) * (sd * self.ple_dim + h * self.ple_dim + sd * self.ple_conv_kernel)
        per = 3 * h * f
        experts, active = L * self.n_routed * per, L * self.top_k * per
        shared, router = L * per, L * (self.n_routed + 1) * h
        emb, head = V * h, (0 if self.tie_embeddings else V * h)
        ngram = len(self.ple_layers) * (self.ngram_size - 1) * self.heads_per_ngram * self.ngram_vocab_base * \
            (self.ple_dim // ((self.ngram_size - 1) * self.heads_per_ngram))
        other = attn + hc + ple + shared + router + emb + head
        return dict(attn=attn, embed=emb, lm_head=head, experts=experts, experts_active=active, dense_mlp=shared,
                    router=router, hyper_conn=hc, ple=ple, ngram_table=ngram, total=other + experts,
                    active=other + active)

    # ---------------------------------------------------------------- stream hooks
    def grms(self, x, w):
        """RMSNorm over each hidden-size group of a [.., k x h] tensor (hc and PLE norms; w already includes the 1)."""
        g = x.float().unflatten(-1, (-1, self.hidden))
        g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + self.rms_eps)
        return g.flatten(-2) * w.float()

    def _mix(self, w: dict, pre: str, x):
        """Hyper-connection read: (mixed input [.., h], normed streams [.., hc x h])."""
        hn = self.grms(x, w[pre + "hc_norm.weight"])
        m = F.silu((hn @ w[pre + "input_mix_weight_down.weight"].float().T) / self.hc)
        m = torch.sigmoid(m @ w[pre + "input_mix_weight_up.weight"].float().T)
        mixed = (m.unflatten(-1, (self.hc, self.hidden)) * hn.unflatten(-1, (self.hc, self.hidden))).mean(-2)
        return mixed, hn

    def _inject(self, w: dict, pre: str, x, y):
        """float32 (the pipeline may keep a stream in fp16; the sum is formed in float32 either way)."""
        hn = self.grms(x, w[pre + "hc_norm.weight"])
        inj = 2 * torch.sigmoid((hn @ w[pre + "block_inject_weight.weight"].float().T) / self.hc)   # [.., hc]
        return x.float() + (y.float().unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    def embed_stream(self, e):
        return e.repeat(*([1] * (e.dim() - 1)), self.hc)

    # the mixes return float32 whatever the stream's dtype (the pipeline keeps its post-attention stream in fp16)
    def mixer_input(self, lw, x):
        return self._mix(lw, "attn_hyper_connection.", x)[0]

    def mixer_residual(self, lw, x, y):
        return self._inject(lw, "attn_hyper_connection.", x, y)

    def mlp_input(self, lw, h):
        return self._mix(lw, "mlp_hyper_connection.", h)[0]

    def mlp_residual(self, lw, h, y):
        return self._inject(lw, "mlp_hyper_connection.", h, y)

    def final_names(self) -> dict:
        p = self._pre + "hyper_connection_mixer."
        return {x: p + x for x in self.HC[:3]}

    def final_hidden(self, fw, x):
        return self._mix(fw, "", x)[0]

    # ---------------------------------------------------------------- PLE (hashed n-gram embeddings)
    def ngram_rows(self, lw: dict, ids: torch.Tensor) -> torch.Tensor:
        """Token ids [B, T] -> global table rows [B, T, (n-1) x heads_per_ngram] (transformers' hashing, no cache:
        the context before the sequence is EOS, and n-grams don't reach back across an EOS)."""
        ids = ids.long().cpu()
        B, T = ids.shape
        n, eos = self.ngram_size, self.eos
        hist = torch.cat([ids.new_full((B, n - 1), eos), ids], 1)
        Lh = hist.shape[1]
        pos = torch.arange(Lh)
        eos_pos = torch.where(hist == eos, pos, -1)
        prev = torch.cat([eos_pos.new_full((B, 1), -1), torch.cummax(eos_pos, 1).values[:, :-1]], 1)
        in_seg = pos - (prev + 1)
        shifted = []
        for s in range(n):
            src = pos - s
            g = hist.gather(1, src.clamp_min(0).expand(B, -1))
            shifted.append(torch.where((in_seg >= s) & (src >= 0), g, torch.full_like(g, eos)))
        mult, sizes, offs = (lw[k].long().cpu() for k in ("ple.mult", "ple.sizes", "ple.offsets"))
        hp = self.heads_per_ngram
        blocks = []
        for ng in range(2, n + 1):
            mixed = shifted[0] * mult[0]
            for p in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[p] * mult[p])
            hs = slice((ng - 2) * hp, (ng - 1) * hp)
            blocks.append(torch.remainder(mixed[..., None], sizes[hs]) + offs[hs])
        return torch.cat(blocks, -1)[:, -T:]

    def pre_block_keys(self, lw):
        return [k for k in lw if k.startswith("ple.")]

    def pre_block(self, lw, x, ids=None):
        if "ple.key_proj.weight" not in lw:
            return x
        if ids is None:
            raise ValueError("this block adds n-gram embeddings: block_forward needs the token ids")
        B, T = ids.shape
        h, hc = self.hidden, self.hc
        emb = lw["ple.table"].lookup(self.ngram_rows(lw, ids)).reshape(B, T, -1).to(x.device)
        key = self.grms(emb @ lw["ple.key_proj.weight"].float().T, lw["ple.norm_key.weight"]).unflatten(-1, (hc, h))
        value = emb @ lw["ple.value_proj.weight"].float().T
        q = self.grms(x, lw["ple.norm_query.weight"]).unflatten(-1, (hc, h))
        gate = (key * q).sum(-1, keepdim=True) / math.sqrt(h)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * value.unsqueeze(-2)
        gvn = self.grms(gv.flatten(-2), lw["ple.norm_conv.weight"])
        dil = self.ngram_size
        pad = (self.ple_conv_kernel - 1) * dil
        c = F.conv1d(F.pad(gvn.transpose(1, 2), (pad, 0)), lw["ple.conv1d.weight"].float(), groups=hc * h,
                     dilation=dil)
        return x + (gv.flatten(-2) + F.silu(c).transpose(1, 2)).to(x.dtype)

    # ---------------------------------------------------------------- MoE routing (+ shared expert)
    @property
    def n_route_cols(self) -> int:
        return self.top_k + 1

    def route_logits(self, logits):
        E = self.n_routed
        probs = torch.softmax(logits[:, :E].float(), dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            w = w / w.sum(-1, keepdim=True)
        idx = torch.cat([idx, torch.full_like(idx[:, :1], E)], 1)
        w = torch.cat([w, torch.sigmoid(logits[:, E:E + 1].float())], 1)
        return idx, w

    # ---------------------------------------------------------------- QSA (indexed attention)
    def _rope(self, x, c, s):
        rd = self.rotary_dim
        return torch.cat([x[..., :rd] * c + self._rot_half(x[..., :rd]) * s, x[..., rd:]], -1)

    def qsa_scores(self, lw, x, cos, sin):
        """QSA indexer block scores [B, T, T // ratio] (-inf for blocks not yet complete at that query)."""
        B, T, _ = x.shape
        r, hd, nh = self.idx_ratio, self.idx_dim, self.idx_heads
        dev = x.device
        qk = x.float() @ lw["self_attn.indexer.index_qk_proj.weight"].float().T
        q = self.rms_norm(qk[..., : nh * hd].reshape(B, T, nh, hd), lw["self_attn.indexer.q_layernorm.weight"],
                          self.rms_eps)
        q = self._rope(q, cos[:T, None].float(), sin[:T, None].float())
        nb = T // r
        pooled = qk[..., nh * hd:][:, : nb * r].reshape(B, nb, r, hd).mean(2)
        pooled = self.rms_norm(pooled, lw["self_attn.indexer.k_layernorm.weight"], self.rms_eps)
        starts = torch.arange(nb, device=dev) * r
        pooled = self._rope(pooled, cos[starts].float(), sin[starts].float())
        scores = torch.relu(torch.einsum("bthd,bnd->btnh", q, pooled)).sum(-1) / math.sqrt(hd)   # [B, T, nb]
        nbq = (torch.arange(T, device=dev) + 1) // r                      # complete blocks visible to query t
        valid = torch.arange(nb, device=dev)[None, :] < nbq[:, None]       # [T, nb]
        return scores.masked_fill(~valid, float("-inf"))

    def qsa_mask(self, lw, x, cos, sin):
        """Token selection of the QSA indexer for every query: bool [B, 1, T, T] (True = attend; causal): the top
        budget / ratio complete blocks by score, plus the incomplete tail. Blocks with exactly equal scores (ReLU
        zeros) are tie-broken by torch.topk, which need not match other implementations."""
        B, T, _ = x.shape
        r = self.idx_ratio
        dev = x.device
        scores = self.qsa_scores(lw, x, cos, sin)
        nb = scores.shape[-1]
        nbq = (torch.arange(T, device=dev) + 1) // r
        valid = torch.isfinite(scores)
        top = scores.topk(min(self.idx_budget // r, nb), -1).indices      # [B, T, K]
        sel = torch.zeros(B, T, nb, dtype=torch.bool, device=dev)
        sel.scatter_(-1, top, True)
        sel &= valid
        tpos = torch.arange(T, device=dev)
        in_blocks = tpos[None, :] < (nbq * r)[:, None]                     # [T(query), T(key)]
        blk = sel[..., (tpos // r).clamp_max(max(nb - 1, 0))] if nb else torch.zeros(B, T, T, dtype=torch.bool,
                                                                                     device=dev)
        tail = (~in_blocks) & (tpos[None, :] <= tpos[:, None])
        return torch.where(in_blocks[None], blk, tail[None])[:, None]

    def gated_attention(self, lw, x, cos, sin, wq=None, tap=None, attn_mask=None):
        T = x.shape[1]
        if attn_mask is None and self.idx_budget and T > self.idx_budget + self.idx_ratio - 1:
            attn_mask = self.qsa_mask(lw, x, cos, sin)
        return super().gated_attention(lw, x, cos, sin, wq, tap=tap, attn_mask=attn_mask)


def tensor_fixup(config: dict):
    """name -> bool: which raw checkpoint tensors Checkpoint.get must turn from w into 1 + w (None: none)."""
    try:
        arch = get_arch(config)
    except NotImplementedError:
        return None
    return arch.zero_centered if hasattr(arch, "zero_centered") else None


ARCHS = {
    "qwen3": Qwen3Arch,
    "qwen3_moe": Qwen3MoeArch,
    "qwen3_5": Qwen35Arch,
    "qwen3_5_text": Qwen35Arch,
    "qwen4_exp": Qwen4ExpArch,
    "qwen4_exp_text": Qwen4ExpArch,
    "qwen4_moe": Qwen4ExpArch,              # Qwen4-35B-A3B: Flash-Next's layout, smaller
    "qwen4_moe_text": Qwen4ExpArch,
    "llama": LlamaArch,
    "mistral": LlamaArch,
    "qwen2": Qwen2Arch,
}


def all_archs(refresh: bool = False) -> dict:
    """Built-in ARCHS plus arch plugins (snug/plugins/archs, ~/.snug/archs, $SNUG_PLUGIN_PATH)."""
    from . import plugins

    out = dict(ARCHS)
    for mod in plugins.load_modules("archs", refresh=refresh):
        out.update(getattr(mod, "ARCHS", {}) or {})
    return out


def get_arch(config: dict) -> Arch:
    mt = config.get("model_type")
    archs = all_archs()
    if mt not in archs:
        raise NotImplementedError(
            f"model_type {mt!r} not supported for compression (supported: {sorted(archs)}). "
            f"`snug support --model <dir>` shows what is missing; `snug agent build --model <dir>` can add it.")
    return archs[mt](config)


def tiny_moe_config(**over) -> dict:
    """A tiny random-weight Qwen3-MoE config for unit tests."""
    c = dict(
        architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe", hidden_size=256, intermediate_size=512,
        moe_intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, vocab_size=512, rms_norm_eps=1e-6,
        rope_theta=1000000.0, max_position_embeddings=4096, tie_word_embeddings=False, decoder_sparse_step=1,
        mlp_only_layers=[], attention_bias=False, torch_dtype="bfloat16", bos_token_id=1, eos_token_id=2,
    )
    c.update(over)
    return c
