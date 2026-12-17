"""Compressed MLP / MoE torch module and block-wise fine-tuning of its continuous parameters.

Trainable: LittleBit scale vectors (u1, mid, v2), LittleBit latent factors U, V (sign via STE),
trellis residual row scales. Frozen: trellis codes (decoded raw values), Hadamard signs, router,
attention (8-bit affine, fixed).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hadamard as had


class STESign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        s = torch.sign(x)
        return torch.where(s == 0, torch.ones_like(s), s)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * (x.abs() < 1).to(g.dtype)


class _Fp16Lin(torch.autograd.Function):
    """y = x @ W16^T in fp16 (fp32 in/out). The input is divided by its max |value| first and the product rescaled
    (no fp16 overflow however large the activations); the input gradient is an fp16 matmul on the gradient divided by
    its max |value| (no underflow of tiny loss gradients). W16 (decoded codes, exact in fp16) is frozen."""

    @staticmethod
    def forward(ctx, x, W16):
        ctx.save_for_backward(W16)
        sx = x.detach().abs().amax().clamp_min(1e-30)
        return ((x / sx).half() @ W16.T).float() * sx

    @staticmethod
    def backward(ctx, g):
        (W16,) = ctx.saved_tensors
        s = g.abs().amax().clamp_min(1e-30)
        return ((g / s).half() @ W16).float() * s, None


class LBNLGroup(nn.Module):
    """E encoded linears [m, n] of one projection (all experts of a layer, or E=1 for dense)."""

    def __init__(self, raw, scale, base: dict | None, sig_in, sig_out, train_latent: bool = True):
        super().__init__()
        # [E, m, n] decoded code values; fp16 (exact) without a base: half the memory of fp32 (Flash-Next: 5 vs 10 GB a
        # layer), and the MPS training path multiplies in fp16 anyway
        self.register_buffer("raw", raw.half() if base is None else raw.float())
        self.register_buffer("sig_in", sig_in.float())         # [n]
        self.register_buffer("sig_out", sig_out.float())       # [m]
        self.scale = nn.Parameter(scale.float().clone())       # [E, m]
        self.has_base = base is not None
        if self.has_base:
            self.U = nn.Parameter(base["U"].float().clone(), requires_grad=train_latent)
            self.V = nn.Parameter(base["V"].float().clone(), requires_grad=train_latent)
            self.u1 = nn.Parameter(base["u1"].float().clone())
            self.mid = nn.Parameter(base["mid"].float().clone())
            self.v2 = nn.Parameter(base["v2"].float().clone())
        self._cache = None

    @property
    def E(self):
        return self.raw.shape[0]

    def param_groups(self, lr_scale: float, lr_latent: float):
        """Adam param groups with lr proportional to each tensor's RMS (Adam steps are ~lr)."""
        groups = []
        for name in ("scale", "u1", "mid", "v2"):
            if hasattr(self, name):
                p = getattr(self, name)
                rms = float(p.detach().pow(2).mean().sqrt().clamp_min(1e-8))
                groups.append({"params": [p], "lr": lr_scale * rms})
        if self.has_base and self.U.requires_grad:
            groups.append({"params": [self.U, self.V], "lr": lr_latent})
        return groups

    # On MPS without a LittleBit base the code matmuls run in fp16 (training and the no-grad passes: final stream,
    # error diagnostics). The codes are exact in fp16 and the inputs are max-normalised, so the only change is ~7e-4
    # relative rounding noise in each output (the streams are stored in fp16 anyway), for 2x faster matmuls
    # (27B MLP, 4096 tokens: 79 vs 157 ms per projection).
    FP16_TRAIN = True

    def rot_forward(self, e: int, xr: torch.Tensor) -> torch.Tensor:
        """Rotated-domain forward for expert e: xr [t, n] -> yr [t, m]."""
        if self.FP16_TRAIN and not self.has_base and xr.device.type == "mps":
            if self._cache is None or self._cache[0] is not self.raw:
                self._cache = (self.raw, self.raw.half())
            return _Fp16Lin.apply(xr, self._cache[1][e]) * self.scale[e]
        y = (xr @ self.raw[e].float().T) * self.scale[e]
        if self.has_base:
            t = ((xr * self.v2[e]) @ STESign.apply(self.V[e]).T) * self.mid[e]
            y = y + (t @ STESign.apply(self.U[e]).T) * self.u1[e]
        return y

    @torch.no_grad()
    def rounded_(self):
        """Round continuous params to their stored precision (fp16) in place."""
        for name in ("scale", "u1", "mid", "v2"):
            if hasattr(self, name):
                p = getattr(self, name)
                p.copy_(p.half().float())

    @torch.no_grad()
    def dense_rot_weight(self, e: int) -> torch.Tensor:
        W = self.raw[e].float() * self.scale[e][:, None]
        if self.has_base:
            Su = torch.sign(self.U[e]); Su[Su == 0] = 1
            Sv = torch.sign(self.V[e]); Sv[Sv == 0] = 1
            W = W + (self.u1[e][:, None] * Su * self.mid[e][None, :]) @ (Sv * self.v2[e][None, :])
        return W


class CompressedMLP(nn.Module):
    """SwiGLU MLP (dense, E=1) or sparse MoE with LittleBit-NL coded projections."""

    def __init__(self, gate: LBNLGroup, up: LBNLGroup, down: LBNLGroup, moe: bool):
        super().__init__()
        self.gate, self.up, self.down = gate, up, down
        self.moe = moe
        # gate and up must share the input rotation (one transform per token)
        assert torch.equal(gate.sig_in, up.sig_in)

    def groups(self):
        return [self.gate, self.up, self.down]

    def expert_rot(self, e: int, xr: torch.Tensor) -> torch.Tensor:
        g = had.inv_t(self.gate.rot_forward(e, xr), self.gate.sig_out)
        u = had.inv_t(self.up.rot_forward(e, xr), self.up.sig_out)
        a = F.silu(g) * u
        ar = had.fwd_t(a, self.down.sig_in)
        return self.down.rot_forward(e, ar)  # rotated output (shared output transform)

    def forward(self, x2d: torch.Tensor, routing=None) -> torch.Tensor:
        xr = had.fwd_t(x2d.float(), self.gate.sig_in)
        if not self.moe:
            yr = self.expert_rot(0, xr)
            return had.inv_t(yr, self.down.sig_out)
        idx, w = routing
        N = x2d.shape[0]
        k = idx.shape[1]
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.gate.E).tolist()
        tok = order // k
        wf = w.reshape(-1)[order].float()
        out = torch.zeros(N, self.down.raw.shape[1], device=x2d.device, dtype=torch.float32)
        s = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            te = tok[s : s + c]
            ye = self.expert_rot(e, xr[te])
            out = out.index_add(0, te, ye * wf[s : s + c, None])
            s += c
        return had.inv_t(out, self.down.sig_out)


def finetune(
    mlp: CompressedMLP,
    h: torch.Tensor,
    target: torch.Tensor,
    norm_fn,
    routing_fn,
    steps: int,
    batch_tokens: int = 4096,
    lr_scale: float = 1e-3,
    lr_latent: float = 2e-4,
    denom: float = 1.0,
    on_step=None,
    seed: int = 0,
    dim_weight: torch.Tensor | None = None,
    residual_fn=None,
):
    """Minimise sum_d w_d (residual(h, mlp(norm(h))) - target)_d^2 over random token batches.

    h, target: [N, d] (fp16/fp32, MPS). norm_fn(h) -> normed input. routing_fn(xn) -> (idx, w) or None.
    residual_fn(h, y) -> block output (default h + y; hyper-connection archs inject y into every stream).
    dim_weight: optional [d] per-dimension weights (mean 1), e.g. the diagonal Fisher of the block output,
    so dimensions the rest of the network ignores (massive activations) do not dominate the loss.
    Returns list of losses (relative: divided by denom).
    """
    params = []
    for g in mlp.groups():
        params += g.param_groups(lr_scale, lr_latent)
    if steps <= 0 or not params:
        return []
    opt = torch.optim.Adam(params, betas=(0.9, 0.99))
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    N = h.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    losses = []
    for step in range(steps):
        frac = step / max(1, steps)
        mult = 0.5 * (1 + math.cos(math.pi * frac)) if step > steps * 0.05 else (step + 1) / max(1, steps * 0.05)
        for pg, b in zip(opt.param_groups, base_lrs):
            pg["lr"] = b * mult
        sel = torch.randint(0, N, (min(batch_tokens, N),), generator=gen).to(h.device)
        hb = h[sel].float()
        tb = target[sel].float()
        xn = norm_fn(hb)
        r = routing_fn(xn) if mlp.moe else None
        y = hb + mlp(xn, r) if residual_fn is None else residual_fn(hb, mlp(xn, r))
        err2 = (y - tb).pow(2)
        loss = (err2 * dim_weight).mean() if dim_weight is not None else err2.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lv = float(loss.detach()) / denom
        losses.append(lv)
        if on_step is not None:
            on_step(step + 1, steps, lv)
    for g in mlp.groups():
        g.rounded_()
    return losses
