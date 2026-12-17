"""Fisher-based sensitivity of every MLP / expert linear (and coded token-mixer linear) and global bit allocation.

Why: the old allocator weighted each tensor by a local proxy (input Hessian x weight energy x usage).
That treats gate/up and down alike and every layer alike, although measurements on Qwen3-0.6B show
down_proj errors cost ~3x more KLD and the first/last layers ~3x more per layer.

Model of the damage (second order, KL(p_orig || p_compressed)):

    dKL_t(k) ~= 1/2 * beta_t * P_t(k)

* beta_t = S_t / (N m): mean squared gradient of the log-likelihood w.r.t. the linear's OUTPUT,
  per output element and per calibration token (zero for tokens not routed to the expert). Labels are
  SAMPLED from the original model's own distribution, which makes the batch-gradient squared norm an
  unbiased estimate of the Fisher trace (cross terms have zero mean). One streamed backward pass.
* P_t(k) = E_routed ||dW x||^2 for the trellis/LDLQ residual at rate k. BlockLDLQ makes the error
  D_ldl-weighted: P_t(k) ~= D(k) * ||R_t||_F^2 / n * tr(D_ldl(H~_t)), with H~ the input second moment in
  the rotated basis, D_ldl its block-LDL pivots (32-col blocks), R the residual after the LittleBit
  base (||R||^2 ~= base_resid * ||W||^2), D(k) the trellis MSE of a unit Gaussian (trellis.GAUSS_MSE).

Allocation minimises sum_t dKL_t(k_t) subject to each tier's average bit budget, over the whole model
at once (greedy marginal gain, plan.allocate).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import hadamard as had
from . import plan as planmod
from .events import Progress

PROJS = ("gate", "up", "down")


LDL_EXACT_MAX = 4096   # larger Hessians (e.g. 17408 for a dense 27B down_proj): float32 on their own device
HGU_CHUNK_BYTES = 4 << 30   # per-chunk budget for a layer's expert gate/up Hessians (fp32); wider layers are chunked


def _ldl_trace(H: torch.Tensor, damp_rel: float = 0.01, g: int = 32, chunk: int = 16) -> np.ndarray:
    """tr(D) of the block-LDL decomposition (blocks of g) used by BlockLDLQ, batched H [E, n, n].

    n <= LDL_EXACT_MAX: float64 on the CPU (as before). Larger n: float32 on H's device with in-place damping (a
    float64 CPU Cholesky of 17408^2 took 34 s and ~12 GB per layer; the compressor's own LDL is float32 too)."""
    out = []
    n = H.shape[-1]
    for s in range(0, H.shape[0], chunk):
        Hd = H[s : s + chunk].cpu().double() if n <= LDL_EXACT_MAX else H[s : s + chunk].float().clone()
        d = Hd.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        Hd.diagonal(dim1=-2, dim2=-1).add_(damp_rel * d[:, None])
        Hf = torch.flip(Hd, [-2, -1])          # J H J
        del Hd
        try:
            C = torch.linalg.cholesky(Hf)      # lower
        except (RuntimeError, NotImplementedError):
            C = torch.linalg.cholesky(Hf.cpu())
        del Hf
        nb = n // g
        Cb = C.reshape(-1, nb, g, nb, g)
        diag = torch.stack([Cb[:, b, :, b, :] for b in range(nb)], 1)  # [e, nb, g, g]
        out.append(diag.cpu().double().pow(2).sum((1, 2, 3)).numpy())
        del C, Cb, diag
    return np.concatenate(out)


class _Acc:
    """Accumulates squared output gradients per (proj, expert) via tensor hooks; ``extra`` token-mixer projections
    (one tensor each) get theirs through ``tap``."""

    def __init__(self, E: int, dev, extra=()):
        self.sizes = {**{p: E for p in PROJS}, **{p: 1 for p in extra}}
        self.S = {p: torch.zeros(n, dtype=torch.float64, device="cpu") for p, n in self.sizes.items()}
        self.buf = {p: torch.zeros(n, dtype=torch.float32, device=dev) for p, n in self.sizes.items()}

    def hook(self, proj: str, e: int):
        def fn(grad):
            self.buf[proj][e] += grad.float().pow(2).sum()
        return fn

    def tap(self, proj, x, y):
        if proj in self.buf and proj not in PROJS and y.requires_grad:
            y.register_hook(self.hook(proj, 0))

    def flush(self):
        for p in self.sizes:
            self.S[p] += self.buf[p].cpu().double()
            self.buf[p].zero_()


class _MixHess:
    """Input second moments of each coded token-mixer stage (rotated by the compressor's signs), via arch taps."""

    def __init__(self, arch, l: int, signs_fn, dev):
        self.stages = arch.mixer_stages(l)
        specs = {s.proj: s for s in arch.attn_specs(l)}
        self.specs = specs
        self.lead = {st[0]: si for si, st in enumerate(self.stages)}
        self.sig = {si: signs_fn(l, f"mix{si}_in", specs[st[0]].in_features) for si, st in enumerate(self.stages)}
        self.H = {si: torch.zeros(specs[st[0]].in_features, specs[st[0]].in_features, device=dev)
                  for si, st in enumerate(self.stages)}

    def tap(self, proj, x, y):
        si = self.lead.get(proj)
        if si is not None:
            xr = had.fwd_t(x.reshape(-1, x.shape[-1]).float(), self.sig[si])
            self.H[si] += xr.T @ xr

    def stats(self, lw, N: int) -> tuple[dict, dict, dict, dict]:
        """-> ldl {proj: [tr]}, w2 {proj: [||W||^2]}, m {proj}, n {proj}."""
        ldl, w2, m, n = {}, {}, {}, {}
        for si, st in enumerate(self.stages):
            tr_ = float(_ldl_trace((self.H[si] / max(1, N))[None])[0])
            for p in st:
                sp = self.specs[p]
                ldl[p], w2[p] = [tr_], [float(lw[p].float().pow(2).sum())]
                m[p], n[p] = sp.out_features, sp.in_features
        return ldl, w2, m, n


def _mlp_instrumented(arch, lw, x2, acc: _Acc | None, router16=None):
    """MLP / MoE forward on x2 [N, d] with output-gradient hooks on gate/up/down outputs."""
    if "router" not in lw:
        g = x2 @ lw["mlp_gate"].T
        u = x2 @ lw["mlp_up"].T
        if acc is not None:
            g.register_hook(acc.hook("gate", 0))
            u.register_hook(acc.hook("up", 0))
        y = (F.silu(g) * u) @ lw["mlp_down"].T
        if acc is not None:
            y.register_hook(acc.hook("down", 0))
        return y
    idx, w = arch.route_logits(x2.float() @ router16.T)
    N = x2.shape[0]
    out = torch.zeros(N, arch.hidden, device=x2.device, dtype=torch.float32)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=arch.n_experts).tolist()
    tok = order // idx.shape[1]
    wf = w.reshape(-1)[order]
    s = 0
    for e, c in enumerate(counts):
        if c == 0:
            continue
        te = tok[s : s + c]
        xe = x2[te]
        g = xe @ lw["experts_gate"][e].float().T     # .float(): experts may be kept in bf16 (Flash-Next)
        u = xe @ lw["experts_up"][e].float().T
        if acc is not None:
            g.register_hook(acc.hook("gate", e))
            u.register_hook(acc.hook("up", e))
        y = (F.silu(g) * u) @ lw["experts_down"][e].float().T
        if acc is not None:
            y.register_hook(acc.hook("down", e))
        out = out.index_add(0, te, y * wf[s : s + c, None])
        s += c
    return out


def _block(arch, lw, x, cos, sin, acc=None, router16=None, tap=None, ids=None):
    x = arch.pre_block(lw, x, ids)
    h = arch.mixer_residual(lw, x, arch.attention(lw, arch.mixer_input(lw, x), cos, sin, tap=tap))
    hn2 = arch.mlp_input(lw, h)
    B, T, D = hn2.shape
    y = _mlp_instrumented(arch, lw, hn2.reshape(B * T, D), acc, router16)
    return arch.mlp_residual(lw, h, y.reshape(B, T, D)), hn2.reshape(B * T, D)


@torch.no_grad()
def _layer_hessian_stats(arch, lw, xn, sig_gu, sig_d, router16, E, hess_shrink: float = 0.0):
    """Routed counts, ||W||^2 and tr(D_ldl) of the rotated input second moments per expert/proj."""
    d = arch.hidden
    moe = router16 is not None
    if moe:
        f = arch.moe_intermediate
        Wg, Wu, Wd = lw["experts_gate"], lw["experts_up"], lw["experts_down"]
    else:
        f = arch.intermediate
        Wg, Wu, Wd = lw["mlp_gate"][None], lw["mlp_up"][None], lw["mlp_down"][None]
    dev = xn.device
    # wide MoE layers (Flash-Next: 513 x 2560^2 fp32 = 13.4 GB) build the gate/up Hessians in expert chunks, one
    # more pass over the tokens each; one chunk (as before) for narrower models
    n_chunks = max(1, math.ceil(E * d * d * 4 / HGU_CHUNK_BYTES)) if moe else 1
    Hgu = torch.zeros(E, d, d, device=dev) if n_chunks == 1 else None
    Spool = None if n_chunks == 1 else torch.zeros(d, d, device=dev)
    Hd = torch.zeros(E, f, f, device=dev)
    cnt = torch.zeros(E, dtype=torch.float64)
    step = int(max(1024, min(16384, 2 ** 26 // max(f, d))))   # bounds the [tokens, f] fp32 intermediates (~256 MB)
    for s in range(0, xn.shape[0], step):
        xb = xn[s : s + step]
        xr = had.fwd_t(xb, sig_gu)
        if not moe:
            Hgu[0] += xr.T @ xr
            a = F.silu(xb @ Wg[0].T) * (xb @ Wu[0].T)
            ar = had.fwd_t(a, sig_d)
            Hd[0] += ar.T @ ar
            cnt[0] += xb.shape[0]
            continue
        idx, _ = arch.route_logits(xb.float() @ router16.T)
        if Spool is not None:
            Spool += (xr.T @ xr) * idx.shape[1]
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        tok = order // idx.shape[1]
        p = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            te = tok[p : p + c]
            if Hgu is not None:
                Hgu[e] += xr[te].T @ xr[te]
            xo = xb[te]
            ar = had.fwd_t(F.silu(xo @ Wg[e].float().T) * (xo @ Wu[e].float().T), sig_d)
            Hd[e] += ar.T @ ar
            cnt[e] += c
            p += c
    from . import ldlq as _ldlq
    n0 = hess_shrink if moe else 0.0
    _ldlq.shrink_to_pool(Hd, cnt.tolist(), n0)
    td = _ldl_trace(Hd)
    if Hgu is not None:
        _ldlq.shrink_to_pool(Hgu, cnt.tolist(), n0)
        tgu = _ldl_trace(Hgu)
    else:
        pool = Spool / max(float(cnt.sum()), 1.0)
        csize = math.ceil(E / n_chunks)
        tgu = []
        for c0 in range(0, E, csize):
            C = list(range(c0, min(E, c0 + csize)))
            lut = torch.full((E,), -1, dtype=torch.long, device=dev)
            lut[c0 : c0 + len(C)] = torch.arange(len(C), device=dev)
            HC = torch.zeros(len(C), d, d, device=dev)
            for s in range(0, xn.shape[0], step):
                xb = xn[s : s + step]
                xr = had.fwd_t(xb, sig_gu)
                idx, _ = arch.route_logits(xb.float() @ router16.T)
                li = lut[idx.reshape(-1)]
                tok = torch.arange(li.numel(), device=dev) // idx.shape[1]
                keep = li >= 0
                li, tok = li[keep], tok[keep]
                order = torch.argsort(li, stable=True)
                li, tok = li[order], tok[order]
                p = 0
                for j, c in enumerate(torch.bincount(li, minlength=len(C)).tolist()):
                    if c:
                        HC[j] += xr[tok[p : p + c]].T @ xr[tok[p : p + c]]
                        p += c
            _ldlq.shrink_to_pool(HC, cnt[c0 : c0 + len(C)].tolist(), n0, Hbar=pool)
            tgu.append(_ldl_trace(HC))
            del HC
        tgu = np.concatenate(tgu)
    if Wg.dtype == torch.float32:
        w2 = {p: W.pow(2).sum((1, 2)).cpu().double().numpy() for p, W in (("gate", Wg), ("up", Wu), ("down", Wd))}
    else:   # 16-bit experts: per expert, so no fp32 copy of the whole layer
        w2 = {p: np.array([float(W[e].float().pow(2).sum()) for e in range(W.shape[0])], dtype=np.float64)
              for p, W in (("gate", Wg), ("up", Wu), ("down", Wd))}
    return cnt.numpy(), w2, {"gate": tgu, "up": tgu, "down": td}


def fisher_stats(ck, arch, tokens: np.ndarray, dev, em, signs_fn, seed: int = 0, bs_tokens: int = 4096,
                 hess_shrink: float = 0.0, mixer: bool = False) -> dict:
    """Streamed forward (store block inputs) + streamed backward with sampled labels.

    signs_fn(layer, name, n) -> torch sign vector (same as the compressor's RHT signs).
    Returns {"N": tokens, "layers": [{"E", "moe", "count", "S": {proj: [E]}, "w2": {...}, "ldl": {...}, "m", "n"}]}.
    """
    nseq, T = tokens.shape
    N = nseq * T
    ids = torch.from_numpy(tokens.astype(np.int64))
    emb = ck.get(arch.embed_name, torch.float32, "cpu")
    x = arch.embed_stream(emb[ids]).to(dev)
    del emb
    cos, sin = arch.rope_cos_sin(T, dev)
    bs = max(1, bs_tokens // T)
    xs = []
    layers = []
    prog = Progress(em, "calibrate", None, 2 * arch.n_layers)
    # ---- forward: store inputs, collect Hessian statistics on the ORIGINAL stream
    with torch.no_grad():
        for l in range(arch.n_layers):
            xs.append(x.half().cpu())
            lw = arch.load_layer(ck, l, dev, torch.float32)
            moe = arch.is_moe_layer(l)
            router16 = lw["router"].half().float() if moe else None
            E = arch.n_experts if moe else 1
            mh = _MixHess(arch, l, signs_fn, dev) if mixer and arch.mixer_stages(l) else None
            xn_all = torch.empty(N, arch.hidden, device=dev)
            for s in range(0, nseq, bs):
                xo, xn = _block(arch, lw, x[s : s + bs], cos, sin, None, router16, tap=mh.tap if mh else None,
                                ids=ids[s : s + bs])
                x[s : s + bs] = xo
                xn_all[s * T : (s + bs) * T] = xn
            f = arch.moe_intermediate if moe else arch.intermediate
            sig_gu = signs_fn(l, "gu_in", arch.hidden)
            sig_d = signs_fn(l, "down_in", f)
            cnt, w2, ldl = _layer_hessian_stats(arch, lw, xn_all, sig_gu, sig_d, router16, E, hess_shrink)
            layers.append(dict(E=E, moe=moe, count=cnt.tolist(), w2={p: v.tolist() for p, v in w2.items()},
                               ldl={p: v.tolist() for p, v in ldl.items()},
                               m={"gate": f, "up": f, "down": arch.hidden}, n={"gate": arch.hidden, "up": arch.hidden,
                                                                               "down": f}))
            if mh is not None:
                ldl_m, w2_m, m_m, n_m = mh.stats(lw, N)
                L_ = layers[-1]
                L_["ldl"].update(ldl_m)
                L_["w2"].update(w2_m)
                L_["m"].update(m_m)
                L_["n"].update(n_m)
                L_["mixer"] = [p for st in mh.stages for p in st]
                del mh
            del lw, xn_all
            if dev.type == "mps":
                torch.mps.empty_cache()
            prog.update(l + 1)
    # ---- head: sampled-label NLL gradient w.r.t. the last hidden state
    gen = torch.Generator(device="cpu").manual_seed(seed + 12345)
    head_name = arch.lm_head_name if (ck.has(arch.lm_head_name) and not arch.tie_embeddings) else arch.embed_name
    head = ck.get(head_name, torch.float32, dev)
    fw = arch.final_weights(ck, dev)
    G = torch.empty_like(x)
    for s in range(nseq):
        xl = x[s : s + 1].clone().requires_grad_(True)
        lg = arch.final_hidden(fw, xl) @ head.T
        with torch.no_grad():
            p = torch.softmax(lg[0].float(), -1).cpu()
            y = torch.multinomial(p, 1, generator=gen)[:, 0].to(dev)
        loss = F.cross_entropy(lg[0], y, reduction="sum")
        loss.backward()
        G[s : s + 1] = xl.grad
    del head, x
    # ---- backward through the blocks, top-down
    for l in range(arch.n_layers - 1, -1, -1):
        lw = arch.load_layer(ck, l, dev, torch.float32)
        moe = layers[l]["moe"]
        router16 = lw["router"].half().float() if moe else None
        acc = _Acc(layers[l]["E"], dev, extra=layers[l].get("mixer", ()))
        # diagonal Fisher of this block's OUTPUT (residual stream after block l), per hidden dim
        layers[l]["gout2"] = (G.float().pow(2).sum((0, 1)) / N).cpu().double().tolist()
        Gp = torch.empty_like(G)
        xin = xs[l]
        for s in range(0, nseq, bs):
            xb = xin[s : s + bs].to(dev).float().requires_grad_(True)
            out, _ = _block(arch, lw, xb, cos, sin, acc, router16, tap=acc.tap if layers[l].get("mixer") else None,
                            ids=ids[s : s + bs])
            out.backward(G[s : s + bs])
            Gp[s : s + bs] = xb.grad
            acc.flush()
        G = Gp
        layers[l]["S"] = {p: acc.S[p].tolist() for p in acc.sizes}
        xs[l] = None
        del lw
        if dev.type == "mps":
            torch.mps.empty_cache()
        prog.update(2 * arch.n_layers - l)
    return dict(N=N, layers=layers)


# ----------------------------------------------------------------------------- allocation

def tensor_coeffs(stats: dict, base_resid: float = 1.0) -> dict:
    """{(layer, expert, proj): c} with dKL_t(k) ~= c * D(k)."""
    N = stats["N"]
    out = {}
    for l, L in enumerate(stats["layers"]):
        for p in L["S"]:                    # MLP / expert projections, then coded token-mixer ones (if any)
            m, n = L["m"][p], L["n"][p]
            br = base_resid if p in PROJS else 1.0    # token-mixer linears have no LittleBit base
            for e in range(len(L["S"][p])):
                beta = L["S"][p][e] / (N * m)
                P1 = br * L["w2"][p][e] / n * L["ldl"][p][e]
                out[(l, e, p)] = 0.5 * beta * P1
    return out


def predict_kld(coeffs: dict, alloc: dict) -> float:
    """Predicted total dKL for an allocation {(l, e, p): k}."""
    D = __import__("snug.trellis", fromlist=["GAUSS_MSE"]).GAUSS_MSE
    return float(sum(c * D[alloc[key]] for key, c in coeffs.items()))


def global_allocation(stats: dict, variant, ranks: dict, base_resid: float, ks=planmod.KS,
                      layer_mult: dict | None = None):
    """Allocate trellis k for every (layer, expert, proj) across the whole model.

    ranks: {proj: LittleBit rank}. Tiers (variants B/C) come from routing usage on the calibration set.
    layer_mult: optional {layer: factor} applied to the second-order coefficients -- measured / predicted KLD per
    layer, which the model gets badly wrong in depth (Qwen3-30B-A3B: early layers 32x, middle ~7x, last 17x).
    Returns (alloc {(l,e,p): k}, tier_of {l: [tier idx per expert]}, predicted dKL).
    """
    coeffs = tensor_coeffs(stats, base_resid)
    if layer_mult:
        coeffs = {key: c * float(layer_mult.get(key[0], 1.0)) for key, c in coeffs.items()}
    tier_of = {}
    units_by_tier = {}
    for l, L in enumerate(stats["layers"]):
        E = L["E"]
        if L["moe"]:
            usage = [c / max(1, stats["N"]) for c in L["count"]]
            tier_of[l] = planmod.assign_tiers(usage, variant)
        else:
            tier_of[l] = [0] * E
        for p in L["S"]:
            m, n = L["m"][p], L["n"][p]
            for e in range(len(L["S"][p])):
                c = coeffs[(l, e, p)]
                # token-mixer linears are always RAM-resident: they share the RAM tier's budget in MoE models
                ti = (tier_of[l][e] if p in PROJS else 0) if L["moe"] else -1
                units_by_tier.setdefault(ti, []).append(
                    planmod.Unit((l, e, p), m, n, max(c, 1e-30) / (m * n), ranks.get(p, 0)))
    alloc = {}
    for ti, units in units_by_tier.items():
        bits = variant.tiers[ti].bits if ti >= 0 else variant.avg_expert_bits
        alloc.update(planmod.allocate(units, bits, ks))
    return alloc, tier_of, predict_kld(coeffs, alloc), coeffs


def save_alloc(path: Path, alloc: dict, tier_of: dict, pred: float, extra: dict | None = None):
    obj = dict(alloc={f"{l}.{e}.{p}": int(k) for (l, e, p), k in alloc.items()},
               tier_of={str(l): t for l, t in tier_of.items()}, predicted_kld=pred, **(extra or {}))
    path.write_text(json.dumps(obj))


def load_alloc(path: Path):
    obj = json.loads(path.read_text())
    alloc = {}
    for key, k in obj["alloc"].items():
        l, e, p = key.split(".")
        alloc[(int(l), int(e), p)] = k
    tier_of = {int(l): t for l, t in obj["tier_of"].items()}
    return alloc, tier_of, obj
