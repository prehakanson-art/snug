"""Plain reference decoder for packed LittleBit-NL models (numpy/torch, no custom kernels).

Rebuilds dense fp32 weights from ``runs/<id>/model/`` exactly as the format defines them, so the
MLX/Metal runtime can be checked against straightforward math:

    W' = diag(scale) C + diag(u1) sign(U) diag(mid) sign(V) diag(v2)      (rotated basis)
    W  = diag(tau) Hm^T W' Hn diag(sigma)                                  (original basis)

where C is the trellis-decoded code matrix (trellis.decode_ref), sigma = sig_in, tau = sig_out.
Attention / embeddings / lm_head are affine dequantised (MLX layout, read without MLX).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from . import hadamard as had
from . import littlebit as lb
from . import trellis as tr
from .arch import get_arch


def _deq_affine(w, s, b, gs: int, bits: int) -> torch.Tensor:
    from .affine import dequantize_t      # portable (no MLX): same layout as mx.dequantize

    return dequantize_t(w, s, b, gs, bits)


def decode_linear(codes: np.ndarray, k: int, m: int, n: int, scale, sig_in, sig_out, L: int = 16,
                  base: dict | None = None) -> torch.Tensor:
    """One encoded linear -> dense W [m, n] float32 (original basis)."""
    C = tr.decode_ref(np.asarray(codes, dtype=np.uint32).reshape(m, n // tr.CHUNK, k), k, L)
    Wr = np.asarray(scale, np.float32)[:, None] * C
    if base is not None:
        Su = lb.unpack_signs(base["sU"], base["r"])  # [m, r]
        Sv = lb.unpack_signs(base["sV"], n)          # [r, n]
        u1 = np.asarray(base["u1"], np.float32)
        mid = np.asarray(base["mid"], np.float32)
        v2 = np.asarray(base["v2"], np.float32)
        Wr = Wr + (u1[:, None] * Su * mid[None, :]) @ (Sv * v2[None, :])
    W = had.unrotate_weight_np(Wr.astype(np.float64), np.asarray(sig_out, np.float64),
                               np.asarray(sig_in, np.float64))
    return torch.from_numpy(W.astype(np.float32))


class ReferenceModel:
    """Dense torch reconstruction of a packed LittleBit-NL model, forward via arch.block_forward."""

    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "littlebit_nl.json").read_text())
        self.config = json.loads((self.dir / "config.json").read_text())
        self.arch = get_arch(self.config)
        self.dev = torch.device(device)
        self.L = self.meta["trellis"]["L"]
        o = self.meta["other"]
        self.gs, self.bits = o["group_size"], o["bits"]
        top = load_file(str(self.dir / "model.safetensors"))
        em, hm = self.meta.get("embed", o), self.meta.get("lm_head", o)
        self.embed = _deq_affine(top["model.embed_tokens.weight"], top["model.embed_tokens.scales"],
                                 top["model.embed_tokens.biases"], em["group_size"], em["bits"])
        if "lm_head.weight" in top:
            self.head = _deq_affine(top["lm_head.weight"], top["lm_head.scales"], top["lm_head.biases"],
                                    hm["group_size"], hm["bits"])
        else:
            self.head = self.embed
        self.final = {k: torch.from_numpy(top[n].astype(np.float32)) for k, n in self.arch.final_names().items()}
        ssd = self.meta["files"].get("ssd")
        self.ssd = load_file(str(self.dir / ssd)) if ssd else {}
        # tables the packed model reads from the original checkpoint (Flash-Next's n-gram embeddings)
        src = self.meta.get("external_source")
        self.source = None
        if src:
            from .ckpt import Checkpoint

            self.source = Checkpoint(src)

    def layer_weights(self, l: int) -> dict:
        """Dense fp32 layer dict in arch.load_layer format."""
        a = self.arch
        lm = self.meta["layers"][l]
        W = load_file(str(self.dir / f"layer_{l:03d}.safetensors"))
        p = a.layer_prefix(l)
        lw = {}
        coded = lm.get("mixer", {})
        for s in a.attn_specs(l):
            b = s.name[: -len(".weight")]
            if s.proj in coded:   # LittleBit-NL coded token-mixer linear (one group, no base)
                pm = coded[s.proj]
                lw[s.proj] = decode_linear(W[b + ".codes"], pm["k"][0], pm["m"], pm["n"], W[b + ".scale"][0],
                                           W[b + ".sig_in"], W[b + ".sig_out"], self.L)
                continue
            lw[s.proj] = _deq_affine(W[b + ".weight"], W[b + ".scales"], W[b + ".biases"], self.gs, self.bits)
        for n_ in a.small_tensors(l):
            if n_ in W:
                lw[n_.split(p)[1]] = torch.from_numpy(W[n_].astype(np.float32))
        for n_, key in a.int_lw_keys(l).items():
            lw[key] = torch.from_numpy(W[n_])
        moe = lm["moe"]
        mp = p + ("mlp.experts." if moe else "mlp.")
        if moe:
            lw["router"] = torch.from_numpy(W[a.router_spec(l).name].astype(np.float32))
        slot = lm["slot"]
        E = lm["num_experts"]
        for proj in ("gate", "up", "down"):
            pm = lm["proj"][proj]
            m, n, r = pm["m"], pm["n"], pm["rank"]
            q = mp + proj + "."
            sig_in, sig_out = W[q + "sig_in"], W[q + "sig_out"]
            mats = []
            for e in range(E):
                k = pm["k"][e]
                if slot[e] >= 0:
                    s = slot[e]
                    off = int(W[q + "code_off"][s])
                    assert int(W[q + "kbits"][s]) == k
                    codes = W[q + "codes"][off : off + m * (n // tr.CHUNK) * k]
                    scale = W[q + "scale"][s]
                    base = None
                    if r > 0:
                        base = dict(r=r, sU=W[q + "sU"][s], sV=W[q + "sV"][s], u1=W[q + "u1"][s],
                                    mid=W[q + "mid"][s], v2=W[q + "v2"][s])
                else:
                    t = f"L{l}.E{e}.{proj}."
                    codes, scale = self.ssd[t + "codes"], self.ssd[t + "scale"]
                    assert int(self.ssd[t + "kbits"][0]) == k
                    base = None
                    if r > 0:
                        base = dict(r=r, **{x: self.ssd[t + x] for x in ("sU", "sV", "u1", "mid", "v2")})
                mats.append(decode_linear(codes, k, m, n, scale, sig_in, sig_out, self.L, base))
            st = torch.stack(mats)
            if moe:
                lw["experts_" + proj] = st
            else:
                lw["mlp_" + proj] = st[0]
        out = {k_: v.to(self.dev) for k_, v in lw.items()}
        if self.source is not None:
            out.update(a.external_lw(self.source, l))
        return out

    @torch.no_grad()
    def hidden(self, ids: np.ndarray) -> torch.Tensor:
        """ids [B, T] -> final normed hidden [B, T, d] float32."""
        a = self.arch
        tid = torch.from_numpy(np.asarray(ids, np.int64))
        x = a.embed_stream(self.embed[tid]).to(self.dev)
        T = x.shape[1]
        cos, sin = a.rope_cos_sin(T, self.dev)
        for l in range(a.n_layers):
            lw = self.layer_weights(l)
            if "router" in lw:
                # runtime/pipeline route with an fp16 router; mirror that
                lw["router"] = lw["router"].half().float()
            x = a.block_forward(lw, x, cos, sin, ids=tid)
        return a.final_hidden({k: v.to(self.dev) for k, v in self.final.items()}, x)

    @torch.no_grad()
    def logits(self, ids: np.ndarray) -> torch.Tensor:
        h = self.hidden(ids)
        return h @ self.head.to(self.dev).T
