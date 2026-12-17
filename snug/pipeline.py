"""Layer-at-a-time LittleBit-NL compression pipeline (``lbmac compress``).

Two activation streams are kept for the calibration tokens:
  X_orig[l] : inputs of block l in the ORIGINAL model
  X_comp[l] : inputs of block l in the COMPRESSED model (outputs of the already-compressed blocks)

Per block l:
  1. stream block l's weights from the safetensors shards (fp32 on MPS)
  2. X_orig[l+1] = Block_orig(X_orig[l])                                (fine-tuning target)
  3. attention q/k/v/o -> MLX affine (other_bits);  h = X_comp + Attn_q(norm(X_comp))
  4. route norm(h) with the (fp16) router; per-expert proxy Hessians H = E[x x^T] in the rotated
     basis using only the tokens routed to each expert; usage + E[gate^2] statistics
  5. allocate trellis k per expert linear (tiers by usage for B/C), compress every expert linear:
     RHT -> LittleBit base (SVD + Joint-ITQ) -> BlockLDLQ trellis residual
  6. fine-tune scales / latent factors (codes frozen) to minimise
     ||h + MLP_c(norm(h)) - X_orig[l+1]||^2,  then X_comp[l+1] = h + MLP_c(norm(h))
  7. write layers/layer_XXX.{safetensors,json}, calib/ activations, state.json; honour PAUSE
Finally ``pack`` assembles runs/<id>/model/.
"""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file as st_load, save_file as st_save

from . import affine
from . import calib
from . import hadamard as had
from . import lbnl
from . import littlebit as lb
from . import plan as planmod
from . import runs
from . import sensitivity as sens
from . import trellis as tr
from .arch import get_arch
from .ckpt import Checkpoint
from .events import Emitter, Progress, memory_stats
from .finetune import CompressedMLP, LBNLGroup, finetune

FORMAT_VERSION = 1


@dataclass
class CompressConfig:
    model: str
    variant: str = "A"
    calib_tokens: int = 262144
    seq_len: int = 2048
    calib_source: str = "wikitext2+c4"
    other_bits: int = 8
    group_size: int = 64
    base_bits: float = 0.0       # LittleBit base off by default (measured: -11% KLD, 2x faster)
    L: int = 16
    window: int = 64
    ft_steps: int = -1            # -1: auto
    ft_batch: int = 4096
    lr_scale: float = 1e-3
    lr_latent: float = 2e-4
    train_latent: bool = True
    damp: float = 0.01
    seed: int = 0
    target_ram_gb: float | None = None
    max_layers: int = -1          # debug: stop after this many layers (no pack)
    device: str = "auto"          # auto: mps (Mac) / cuda / xpu / cpu
    alloc: str = "fisher"         # "fisher": global Fisher/LDL-aware allocation; "proxy": old per-layer proxy
    fisher_tokens: int = 16384    # calibration tokens used for the sensitivity (backward) pass
    hess_shrink: float = 8192.0   # MoE: pseudo-tokens of the layer's pooled Hessian mixed into each expert's (0 = off)
    layer_mult: str = ""          # JSON {"layers": {l: factor}}: per-layer sensitivity correction for the allocation
    ft_weight: str = "fisher"     # "fisher": block-output dims weighted by diagonal Fisher; "mse": plain
    code_mixer: bool = True       # LittleBit-code the token-mixer linears where the arch supports it (Qwen3.5 hybrid)
    bits: float | None = None     # variant A's average b/w for the coded linears (None: 3.1)
    embed_bits: int | None = None # embedding table affine bits (None: other_bits)
    head_bits: int | None = None  # lm_head affine bits (None: other_bits; tied: embed_bits)

    def embed_head_bits(self, tied: bool) -> tuple[int, int]:
        return planmod.embed_head_bits(self.other_bits, self.embed_bits, self.head_bits, tied)


class Paused(Exception):
    pass


def _dev(cfg):
    from .host import torch_device

    if cfg.device in ("auto", "", None):
        return torch.device(torch_device())
    if cfg.device == "mps" and not torch.backends.mps.is_available():
        return torch.device(torch_device())
    return torch.device(cfg.device)


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def _empty_cache(dev):
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


def _to16(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-65000, 65000).half()


class Compressor:
    def __init__(self, cfg: CompressConfig, rd: Path, em: Emitter, resume: bool):
        self.cfg = cfg
        self.rd = rd
        self.em = em
        self.resume = resume
        self.ck = Checkpoint(cfg.model)
        self.arch = get_arch(self.ck.config)
        self.dev = _dev(cfg)
        self.variant = planmod.get_variant(cfg.variant, cfg.other_bits, cfg.base_bits, bits=cfg.bits,
                                           embed_bits=cfg.embed_bits, head_bits=cfg.head_bits)
        self.model_name = Path(cfg.model).name
        (rd / "calib").mkdir(parents=True, exist_ok=True)
        (rd / "layers").mkdir(parents=True, exist_ok=True)
        self.bit_carry = 0.0  # running (target - used) expert bits, for small per-layer unit counts
        self.galloc = None    # global allocation {(layer, expert, proj): k} (alloc == "fisher")
        self.gtier = None
        self.fstats = None
        self.coeffs = None

    # ------------------------------------------------------------------ helpers
    def check_pause(self, layer):
        if runs.pause_requested(self.rd):
            raise Paused(layer)

    def signs(self, layer: int, name: str, n: int) -> torch.Tensor:
        seed = had.seed_for(self.model_name, layer, name, self.cfg.seed)
        return torch.tensor(had.random_signs(n, seed), device=self.dev)

    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.cfg.model)

    def state(self) -> dict:
        return runs.read_state(self.rd) or {}

    def save_state(self, **upd):
        st = self.state()
        st.update(upd)
        runs.write_state(self.rd, st)

    # ------------------------------------------------------------------ calibration
    def calibrate(self):
        self.calib_tokens()
        return self.embed_streams()

    def calib_tokens(self):
        cfg, arch = self.cfg, self.arch
        cd = self.rd / "calib"
        tok_path = cd / "tokens.npy"
        if tok_path.exists():
            tokens = np.load(tok_path)
        else:
            self.em.emit("stage", stage="calibrate", layer=None, message="building calibration set")
            if cfg.calib_source == "random":
                tokens = calib.calibration_tokens(None, cfg.calib_tokens, cfg.seq_len, "random", cfg.seed, arch.vocab)
            else:
                tokens = calib.calibration_tokens(self.tokenizer(), cfg.calib_tokens, cfg.seq_len, cfg.calib_source,
                                                  cfg.seed)
            np.save(tok_path, tokens)
        self.tokens = tokens
        self.n_seq, self.T = tokens.shape
        self.N = self.n_seq * self.T
        self.em.log(f"calibration: {self.n_seq} x {self.T} = {self.N} tokens")

    def embed_streams(self):
        """Block-0 inputs of both streams: original (bf16 -> fp32) and embed-bits-quantised embeddings, fp16 on the
        device (gathered in chunks: a 262k x 5120 fp32 temporary would be 5.4 GB per stream)."""
        cfg, arch, dev = self.cfg, self.arch, self.dev
        emb = self.ck.get(arch.embed_name, torch.float32, "cpu")
        (eq, emb_deq) = affine.quantize(emb, cfg.embed_head_bits(arch.tie_embeddings)[0], cfg.group_size)
        self.embed_q = eq
        ids = torch.from_numpy(self.tokens.reshape(-1).astype(np.int64))
        X_orig = torch.empty(self.N, arch.stream_dim, dtype=torch.float16, device=dev)
        X_comp = torch.empty_like(X_orig)
        for s in range(0, self.N, 32768):
            X_orig[s : s + 32768] = _to16(arch.embed_stream(emb[ids[s : s + 32768]])).to(dev)
            X_comp[s : s + 32768] = _to16(arch.embed_stream(emb_deq[ids[s : s + 32768]])).to(dev)
        del emb, emb_deq
        return X_orig, X_comp

    def load_acts(self, layer: int):
        cd = self.rd / "calib"
        xo = torch.from_numpy(np.load(cd / f"x_orig_{layer:03d}.npy")).to(self.dev)
        xc = torch.from_numpy(np.load(cd / f"x_comp_{layer:03d}.npy")).to(self.dev)
        return xo, xc

    def save_acts(self, layer: int, xo: torch.Tensor, xc: torch.Tensor):
        cd = self.rd / "calib"
        for nm, x in (("x_orig", xo), ("x_comp", xc)):
            tmp = cd / f"{nm}_{layer:03d}.tmp.npy"
            np.save(tmp, x.cpu().numpy())
            os.replace(tmp, cd / f"{nm}_{layer:03d}.npy")
        for old in cd.glob("x_*_*.npy"):
            try:
                li = int(old.stem.split("_")[-1])
            except ValueError:
                continue
            if li < layer:
                old.unlink()

    # ------------------------------------------------------------------ main loop
    def run(self):
        cfg, arch, em = self.cfg, self.arch, self.em
        st = self.state()
        start = int(st.get("layers_done", 0)) if self.resume else 0
        self.bit_carry = float(st.get("bit_carry", 0.0)) if self.resume else 0.0
        t_run0 = time.time()
        prev_seconds = float(st.get("seconds", 0.0)) if self.resume else 0.0
        self.save_state(status="running", pid=os.getpid(), layers_done=start, num_layers=arch.n_layers,
                        stage="calibrate", bit_carry=self.bit_carry)
        # the sensitivity pass runs before the calibration activation streams are put on the device (27B: 5.4 GB)
        if start == 0:
            self.calib_tokens()
            self.prepare_alloc()
            X_orig, X_comp = self.embed_streams()
        else:
            self.tokens = np.load(self.rd / "calib" / "tokens.npy")
            self.n_seq, self.T = self.tokens.shape
            self.N = self.n_seq * self.T
            self.prepare_alloc()
            X_orig, X_comp = self.load_acts(start)
            em.log(f"resuming at layer {start}")
        n_layers = arch.n_layers if cfg.max_layers < 0 else min(arch.n_layers, start + cfg.max_layers)
        for l in range(start, n_layers):
            self.check_pause(l)
            t0 = time.time()
            X_orig, X_comp, info = self.compress_layer(l, X_orig, X_comp)
            secs = time.time() - t0
            self.save_acts(l + 1, X_orig, X_comp)
            st = self.state()
            layers = st.get("layers", {})
            layers[str(l)] = dict(info, seconds=secs)
            self.save_state(layers_done=l + 1, layers=layers, stage="layer_done", bit_carry=self.bit_carry,
                            seconds=prev_seconds + time.time() - t_run0)
            em.emit("layer_done", layer=l, seconds=round(secs, 2), bits_avg=info["bits_avg"],
                    recon_error_before=info["recon_before"], recon_error_after=info["recon_after"],
                    bytes=info["bytes"], est_kld=info.get("est_kld"), pred_dkl=info.get("pred_dkl"),
                    route_overlap=info.get("route_overlap"))
            em.memory(self.rd)
            _empty_cache(self.dev)
        if n_layers < arch.n_layers:
            em.log(f"stopped after layer {n_layers - 1} (--max-layers)")
            self.save_state(status="paused", stage="max_layers")
            return None
        self.check_pause(arch.n_layers)
        out = self.pack()
        total = prev_seconds + time.time() - t_run0
        self.save_state(status="done", stage="done", seconds=total)
        return dict(seconds=total, **out)

    def base_ranks(self, d: int, f: int) -> dict:
        b = self.cfg.base_bits
        return {"gate": lb.base_rank(f, d, b), "up": lb.base_rank(f, d, b), "down": lb.base_rank(d, f, b)}

    def prepare_alloc(self):
        """Fisher sensitivity pass on the original model (cached in calib/fisher.json) + global allocation."""
        cfg, arch, em = self.cfg, self.arch, self.em
        if cfg.alloc != "fisher":
            return
        path = self.rd / "calib" / "fisher.json"
        stats = runs.read_json(path)
        if stats is None:
            nf = max(1, min(self.n_seq, math.ceil(cfg.fisher_tokens / self.T)))
            em.emit("stage", stage="calibrate", layer=None,
                    message=f"sensitivity pass (Fisher, {nf * self.T} tokens)")
            self.save_state(stage="sensitivity")
            t0 = time.time()
            stats = sens.fisher_stats(self.ck, arch, self.tokens[:nf], self.dev, em, self.signs, seed=cfg.seed,
                                      hess_shrink=cfg.hess_shrink, mixer=cfg.code_mixer)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(stats))
            os.replace(tmp, path)
            em.log(f"sensitivity pass {time.time() - t0:.0f}s")
            _empty_cache(self.dev)
        f = arch.moe_intermediate if arch.n_experts else arch.intermediate
        ranks = self.base_ranks(arch.hidden, f)
        base_resid = 0.8 if cfg.base_bits > 0 else 1.0
        layer_mult = None
        if cfg.layer_mult:
            lm_obj = json.loads(Path(cfg.layer_mult).read_text())
            layer_mult = {int(l): float(v) for l, v in lm_obj["layers"].items()}
            (self.rd / "calib" / "layer_mult.json").write_text(json.dumps(lm_obj, indent=1))
            em.log(f"per-layer sensitivity factors from {cfg.layer_mult}: "
                   f"{min(layer_mult.values()):.1f}x .. {max(layer_mult.values()):.1f}x")
        alloc, tier_of, pred, coeffs = sens.global_allocation(stats, self.variant, ranks, base_resid,
                                                              layer_mult=layer_mult)
        sens.save_alloc(self.rd / "calib" / "alloc.json", alloc, tier_of, pred)
        self.galloc, self.gtier, self.fstats, self.coeffs = alloc, tier_of, stats, coeffs
        em.log(f"global allocation: predicted dKL {pred:.4f} (model estimate; measured KLD is typically ~2x)")

    def _dim_weight(self, l: int):
        if self.cfg.ft_weight != "fisher" or self.fstats is None:
            return None
        g = torch.tensor(self.fstats["layers"][l]["gout2"], dtype=torch.float32, device=self.dev)
        return g / g.mean().clamp_min(1e-30)

    # ------------------------------------------------------------------ one block
    def compress_layer(self, l: int, X_orig: torch.Tensor, X_comp: torch.Tensor):
        cfg, arch, dev, em = self.cfg, self.arch, self.dev, self.em
        moe = arch.is_moe_layer(l)
        em.emit("stage", stage="capture", layer=l, message="loading weights / original forward")
        self.save_state(stage="capture")
        lw = arch.load_layer(self.ck, l, dev, torch.float32)
        cos, sin = arch.rope_cos_sin(self.T, dev)
        bs = self._seq_batch()
        d, sd = arch.hidden, arch.stream_dim      # MLP / mixer width; residual-stream width (hyper-connections)
        Xo3 = X_orig.view(self.n_seq, self.T, sd)
        Xc3 = X_comp.view(self.n_seq, self.T, sd)
        X_orig_next = torch.empty_like(X_orig)
        Xon3 = X_orig_next.view(self.n_seq, self.T, sd)
        prog = Progress(em, "capture", l, 2 * self.n_seq)
        # inputs added before the block (Flash-Next's n-gram layer): applied to both streams once (needs the token
        # ids), then left out of lw so no later forward adds them again; lw_all keeps them for packing
        lw_all = lw
        pre_keys = arch.pre_block_keys(lw)
        if pre_keys:
            with torch.no_grad():
                for s in range(0, self.n_seq, bs):
                    ids = torch.from_numpy(self.tokens[s : s + bs].astype(np.int64))
                    Xo3[s : s + bs] = _to16(arch.pre_block(lw, Xo3[s : s + bs].float(), ids))
                    Xc3[s : s + bs] = _to16(arch.pre_block(lw, Xc3[s : s + bs].float(), ids))
            lw = {k: v for k, v in lw.items() if k not in pre_keys}
        res_fn = lambda hb, y: arch.mlp_residual(lw, hb, y)
        with torch.no_grad():
            for s in range(0, self.n_seq, bs):
                Xon3[s : s + bs] = _to16(arch.block_forward(lw, Xo3[s : s + bs].float(), cos, sin))
                prog.update(s + bs)
        self.check_pause(l)
        # ---- token mixer: LittleBit-NL coded projections (stage by stage), the rest MLX affine; compressed stream
        coded = {p for st in self.mixer_stages(l) for p in st}
        attn_q, attn_w = {}, {}
        for spec in arch.attn_specs(l):
            if spec.proj in coded:
                continue
            (wq, sc, bi), deq = affine.quantize(lw[spec.proj], cfg.other_bits, cfg.group_size)
            attn_q[spec.proj] = (wq, sc, bi)
            attn_w[spec.proj] = deq
        mix_enc = {}
        if coded:
            em.emit("stage", stage="compress_layer", layer=l, message="token mixer")
            w_mix, mix_enc = self._compress_mixer(l, lw, X_comp, Xc3, cos, sin, bs, attn_w)
            attn_w.update(w_mix)
            self.check_pause(l)
        # post-mixer stream: fp16 like the block streams for hyper-connection archs (Flash-Next: 5.4 GB in fp32 at
        # 131k tokens x 10240); fp32 as before otherwise
        h = torch.empty(self.N, sd, device=dev, dtype=torch.float16 if sd != d else torch.float32)
        h3 = h.view(self.n_seq, self.T, sd)
        with torch.no_grad():
            for s in range(0, self.n_seq, bs):
                xc = Xc3[s : s + bs].float()
                h3[s : s + bs] = arch.mixer_residual(lw, xc, arch.attention(lw, arch.mixer_input(lw, xc), cos, sin,
                                                                            attn_w))
                prog.update(self.n_seq + s + bs)
        norm_fn = lambda x: arch.mlp_input(lw, x)
        _empty_cache(dev)   # capture / mixer transients (the MPS allocator keeps freed blocks until asked)
        # ---- MLP / MoE structure
        if moe:
            E, f = arch.n_experts, arch.moe_intermediate
            Wg, Wu, Wd = lw["experts_gate"], lw["experts_up"], lw["experts_down"]
            router16 = lw["router"].half().float()
            routing_fn = lambda xn: self._route(router16, xn)
        else:
            E, f = 1, arch.intermediate
            Wg, Wu, Wd = lw["mlp_gate"][None], lw["mlp_up"][None], lw["mlp_down"][None]
            routing_fn = None
        sig_gu = self.signs(l, "gu_in", d)
        tau_g = self.signs(l, "gate_out", f)
        tau_u = self.signs(l, "up_out", f)
        sig_d = self.signs(l, "down_in", f)
        tau_d = self.signs(l, "down_out", d)
        # ---- routing drift: share of each token's top-k experts that the compressed stream still picks
        route_overlap = self._route_overlap(lw, Xo3, h, cos, sin, norm_fn, router16) if moe else None
        if route_overlap is not None:
            em.emit("metric", name="route_overlap", value=route_overlap, step=l, layer=l)
        # ---- Hessians + routing stats. Wide MoE layers build their gate/up Hessians chunk by chunk of experts, one
        # more pass over the tokens per chunk (Flash-Next: 513 experts x 2560^2 fp32 = 13.4 GB at once, plus the
        # damped copy and the LDLQ feedback factors of the same size)
        em.emit("stage", stage="capture", layer=l, message="hessians")
        n_chunks = max(1, math.ceil(E * d * d * 4 / self.HGU_CHUNK_BYTES)) if moe else 1
        if n_chunks > 1 and self.galloc is None:
            raise SystemExit(f"layer {l}: {E} experts need the Fisher allocation (--alloc fisher)")
        Hgu, Hd, cnt, g2, gu_pool = self._hessians(h, norm_fn, routing_fn, Wg, Wu, sig_gu, sig_d, E, f,
                                                   gu=n_chunks == 1)
        self.check_pause(l)
        usage = (cnt / max(1, self.N)).tolist()
        # ---- tiers and bit allocation
        tier_of = planmod.assign_tiers(usage, self.variant) if moe else [0] * E
        ranks = {}
        for proj, (m_, n_) in (("gate", (f, d)), ("up", (f, d)), ("down", (d, f))):
            ranks[proj] = lb.base_rank(m_, n_, cfg.base_bits)
        Wn = {"gate": Wg, "up": Wu, "down": Wd}
        alloc = {}
        tiers = self.variant.tiers if moe else [planmod.Tier(1.0, self.variant.avg_expert_bits, "ram")]
        if self.galloc is not None:
            tier_of = self.gtier[l] if moe else [0] * E
            alloc = {(e, proj): self.galloc[(l, e, proj)] for e in range(E) for proj in ("gate", "up", "down")}
        else:   # proxy allocation inside the layer
            Hn = {"gate": Hgu, "up": Hgu, "down": Hd}
            units_by_tier = {}
            for e in range(E):
                p_e = usage[e] if moe else 1.0
                g2m = float(g2[e] / max(1.0, cnt[e])) if moe else 1.0
                for proj in ("gate", "up", "down"):
                    W = Wn[proj][e].float()
                    m_, n_ = W.shape
                    trH = float(Hn[proj][e].diagonal().mean())
                    w = max(p_e, 1e-6) * max(g2m, 1e-6) * float(W.pow(2).mean()) * max(trH, 1e-12)
                    units_by_tier.setdefault(tier_of[e], []).append(planmod.Unit((e, proj), m_, n_, w, ranks[proj]))
            for ti, units in units_by_tier.items():
                numel = sum(u.numel for u in units)
                target = tiers[ti].bits
                # carry the rounding error of previous layers (dense models have only 3 units/layer)
                adj = target + (self.bit_carry / numel if (not moe) else 0.0)
                a = planmod.allocate(units, adj)
                used = sum(u.bits(a[u.key]) * u.numel for u in units)
                if not moe:
                    self.bit_carry += target * numel - used
                alloc.update(a)
        # ---- compress every expert linear (chunk by chunk of experts; one chunk = all experts, as before, for
        # every model narrower than Flash-Next)
        em.emit("stage", stage="compress_layer", layer=l, message=f"{E * 3} linears")
        self.save_state(stage="compress_layer")
        enc = {}  # proj -> dict(e -> (k, codes, scale, raw, base))
        csize = math.ceil(E / n_chunks)
        chunks = [list(range(s, min(E, s + csize))) for s in range(0, E, csize)]
        total_blocks = sum(Wn[proj].shape[2] // tr.CHUNK for C in chunks for proj in ("gate", "up", "down")
                           for _ in {alloc[(e, proj)] for e in C})
        prog = Progress(em, "compress_layer", l, total_blocks)
        done_blocks = 0
        tsig = {"gate": (tau_g, sig_gu), "up": (tau_u, sig_gu), "down": (tau_d, sig_d)}
        stats = []
        # LDLQ feedback factors (gate and up share the input Hessian); CPU float32
        from . import ldlq as _ldlq
        Afb_d = _ldlq.block_udu_feedback(_ldlq.damp(Hd, cfg.damp))
        for ci, C in enumerate(chunks):
            self.check_pause(l)
            if Hgu is None:
                em.emit("stage", stage="capture", layer=l,
                        message=f"hessians, experts {C[0]}-{C[-1]} (chunk {ci + 1}/{len(chunks)})")
                HguC = self._hgu_chunk(h, norm_fn, routing_fn, sig_gu, C, cnt, gu_pool)
                loc = {e: i for i, e in enumerate(C)}
            else:
                HguC, loc = Hgu, {e: e for e in C}
            AfbC = _ldlq.block_udu_feedback(_ldlq.damp(HguC, cfg.damp))
            for proj in ("gate", "up", "down"):
                for k in sorted({alloc[(e, proj)] for e in C}):
                    es = [e for e in C if alloc[(e, proj)] == k]
                    self.check_pause(l)
                    tau, sig = tsig[proj]
                    es_t = torch.tensor(es, device=dev)
                    Wr = had.rotate_weight_t(Wn[proj][es_t].float(), tau, sig)
                    if proj == "down":
                        H, A = Hd[es_t], Afb_d[es_t.cpu()]
                    else:
                        li = torch.tensor([loc[e] for e in es], device=dev)
                        H, A = HguC[li], AfbC[li.cpu()]
                    lcfg = lbnl.LBNLConfig(k=k, rank=ranks[proj], L=cfg.L, window=cfg.window, damp=cfg.damp)
                    nb = Wr.shape[2] // tr.CHUNK
                    base_done = done_blocks

                    def cb(b, tot, base_done=base_done):
                        prog.update(base_done + b)

                    e_enc, _ = lbnl.compress(Wr, H, lcfg, progress=cb, A=A)
                    del A
                    done_blocks += nb
                    stats.append(dict(proj=proj, k=k, n=len(es), **e_enc.stats))
                    enc.setdefault(proj, {})
                    for i, e in enumerate(es):
                        enc[proj][e] = dict(
                            k=k, codes=e_enc.codes[i], scale=e_enc.scale[i], raw=e_enc.raw[i],
                            base=None if e_enc.base is None else {kk: v[i] for kk, v in e_enc.base.items()},
                        )
                    del Wr, H, e_enc
                    _empty_cache(dev)
            del HguC, AfbC
            _empty_cache(dev)
        del Hgu, Hd, Afb_d
        _empty_cache(dev)
        # ---- fine-tune
        def group(proj, sig_in, sig_out):
            raw = torch.stack([enc[proj][e]["raw"] for e in range(E)]).to(dev)
            scale = torch.stack([enc[proj][e]["scale"] for e in range(E)]).to(dev)
            base = None
            if ranks[proj] > 0:
                base = {kk: torch.stack([enc[proj][e]["base"][kk] for e in range(E)]).to(dev)
                        for kk in ("U", "V", "u1", "mid", "v2")}
            return LBNLGroup(raw, scale, base, sig_in, sig_out, cfg.train_latent)

        mlp = CompressedMLP(group("gate", sig_gu, tau_g), group("up", sig_gu, tau_u), group("down", sig_d, tau_d), moe)
        dimw = self._dim_weight(l)
        denom = self._wmean_diff(X_orig_next, X_orig, dimw)
        orig_mlp = self._orig_mlp_fn(Wg, Wu, Wd, moe, routing_fn)
        recon_before = self._mlp_err(mlp, orig_mlp, h, norm_fn, routing_fn)
        block_before = self._block_err(mlp, h, X_orig_next, norm_fn, routing_fn, denom, dimw, res_fn)
        steps = cfg.ft_steps if cfg.ft_steps >= 0 else int(min(256, max(32, 2 * self.N // cfg.ft_batch)))
        em.emit("stage", stage="finetune_layer", layer=l, message=f"{steps} steps")
        self.save_state(stage="finetune_layer")
        prog = Progress(em, "finetune_layer", l, steps)

        def on_step(i, n, loss):
            prog.update(i)
            if i % 8 == 0 or i == n:
                em.emit("metric", name=f"ft_loss_L{l}", value=loss, step=i)
            if i % 16 == 0 or i == n:
                self.check_pause(l)

        losses = finetune(mlp, h, X_orig_next, norm_fn, routing_fn, steps, cfg.ft_batch, cfg.lr_scale, cfg.lr_latent,
                          denom=denom, on_step=on_step, seed=cfg.seed + l, dim_weight=dimw, residual_fn=res_fn)
        for g in mlp.groups():
            g.rounded_()
        recon_after = self._mlp_err(mlp, orig_mlp, h, norm_fn, routing_fn)
        block_after = self._block_err(mlp, h, X_orig_next, norm_fn, routing_fn, denom, dimw, res_fn)
        em.emit("metric", name=f"block_err_L{l}", value=block_after, step=steps)
        em.log(f"layer {l}: MLP rel err {recon_before:.5f} -> {recon_after:.5f}, block objective "
               f"{block_before:.5f} -> {block_after:.5f} after {steps} ft steps")
        # ---- next compressed-stream input
        X_comp_next = torch.empty_like(X_comp)
        with torch.no_grad():
            for s in range(0, self.N, 16384):
                hb = h[s : s + 16384]
                xn = norm_fn(hb)
                X_comp_next[s : s + 16384] = _to16(res_fn(hb, mlp(xn, routing_fn(xn) if moe else None)))
        est_kld = self._est_kld(l, X_comp_next, X_orig_next)
        pred_dkl = None
        if self.coeffs is not None:
            pred_dkl = float(sum(c * tr.GAUSS_MSE[self.galloc[key]] for key, c in self.coeffs.items() if key[0] == l))
        if est_kld is not None:
            em.emit("metric", name="est_kld", value=est_kld, step=l, layer=l)
            em.log(f"layer {l}: running KLD estimate {est_kld:.4f} (diagonal-Fisher of the drift so far)")
        # ---- pack layer
        em.emit("stage", stage="pack", layer=l, message="writing layer")
        nbytes, bits_avg, meta = self._write_layer(l, lw_all, attn_q, mlp, enc, alloc, tier_of, ranks, moe, E, usage,
                                                   dict(sig_gu=sig_gu, tau_g=tau_g, tau_u=tau_u, sig_d=sig_d,
                                                        tau_d=tau_d), mix_enc)
        for p_, me in mix_enc.items():
            stats.append(dict(proj=p_, k=me["k"], n=1, **me["stats"]))
        info = dict(bits_avg=bits_avg, recon_before=recon_before, recon_after=recon_after, bytes=nbytes,
                    block_before=block_before, block_after=block_after, est_kld=est_kld, pred_dkl=pred_dkl,
                    route_overlap=route_overlap,
                    ft_steps=steps, compress_stats=stats,
                    k_hist={str(k): sum(1 for v in alloc.values() if v == k) for k in planmod.KS})
        del lw, lw_all, mlp, h, enc
        return X_orig_next, X_comp_next, info

    # ------------------------------------------------------------------ pieces
    def mixer_stages(self, l: int) -> list[list[str]]:
        return self.arch.mixer_stages(l) if self.cfg.code_mixer else []

    def _mixer_k(self, l: int, proj: str) -> int:
        if self.galloc is not None and (l, 0, proj) in self.galloc:
            return int(self.galloc[(l, 0, proj)])
        return 4  # proxy allocation mode: no sensitivity numbers for the mixer

    @torch.no_grad()
    def _compress_mixer(self, l, lw, X_comp, Xc3, cos, sin, bs, attn_w):
        """Code the token-mixer projections stage by stage (GPTQ order on the compressed stream): a stage's input
        Hessian comes from the compressed block input (stage 0) or from running the mixer with the stages already
        coded (later stages, captured with an arch tap). Returns ({proj: W_hat, original basis}, {proj: encoding})."""
        cfg, arch, dev = self.cfg, self.arch, self.dev
        from . import ldlq as _ldlq

        specs = {s.proj: s for s in arch.attn_specs(l)}
        Wcur = {p: lw[p] for p in specs}
        Wcur.update(attn_w)                     # affine-dequantised non-coded projections
        enc = {}
        for si, stage in enumerate(self.mixer_stages(l)):
            n_in = specs[stage[0]].in_features
            sig = self.signs(l, f"mix{si}_in", n_in)
            H = torch.zeros(n_in, n_in, device=dev)
            if si == 0:
                for s in range(0, self.N, 32768):
                    xr = had.fwd_t(arch.mixer_input(lw, X_comp[s : s + 32768].float()), sig)
                    H += xr.T @ xr
            else:
                lead = stage[0]

                def tap(proj, x, y, lead=lead, sig=sig, H=H):
                    if proj == lead:
                        xr = had.fwd_t(x.reshape(-1, x.shape[-1]).float(), sig)
                        H.add_(xr.T @ xr)

                for s in range(0, self.n_seq, bs):
                    xc = Xc3[s : s + bs].float()
                    arch.attention(lw, arch.mixer_input(lw, xc), cos, sin, Wcur, tap=tap)
            H /= self.N
            A = _ldlq.block_udu_feedback(_ldlq.damp(H[None], cfg.damp))
            for proj in stage:
                W = lw[proj]
                m = W.shape[0]
                tau = self.signs(l, f"mix_{proj}_out", m)
                k = self._mixer_k(l, proj)
                lcfg = lbnl.LBNLConfig(k=k, rank=0, L=cfg.L, window=cfg.window, damp=cfg.damp)
                e_enc, _ = lbnl.compress(had.rotate_weight_t(W[None], tau, sig), H[None], lcfg, A=A)
                scale16 = e_enc.scale[0].half()
                What = scale16.float().to(dev)[:, None] * e_enc.raw[0].float().to(dev)   # exactly what is packed
                Wcur[proj] = had.unrotate_weight_t(What, tau, sig)
                enc[proj] = dict(k=k, codes=e_enc.codes[0], scale=scale16, sig_in=sig, sig_out=tau, m=m, n=n_in,
                                 stats=e_enc.stats)
                del What
            del H, A
            _empty_cache(dev)
        return {p: Wcur[p] for st in self.mixer_stages(l) for p in st}, enc

    def _route(self, router16, xn):
        return self.arch.route_logits(xn.float() @ router16.T)

    @torch.no_grad()
    def _route_overlap(self, lw, Xo3, h, cos, sin, norm_fn, router16, max_tokens=65536):
        """Mean |topk(orig) & topk(comp)| / k at this layer's router: original block input with original
        attention vs the compressed stream (compressed attention). 1.0 = no routing flips."""
        arch, T, d = self.arch, self.T, self.arch.hidden
        ns = min(self.n_seq, max(1, max_tokens // T))
        bs = self._seq_batch()
        same = tot = 0.0
        for s in range(0, ns, bs):
            e = min(ns, s + bs)
            xo = Xo3[s:e].float()
            ho = arch.mixer_residual(lw, xo, arch.attention(lw, arch.mixer_input(lw, xo), cos, sin))
            io, _ = self._route(router16, norm_fn(ho).reshape(-1, d))
            ic, _ = self._route(router16, norm_fn(h[s * T : e * T]))
            same += float((io[:, :, None] == ic[:, None, :]).any(-1).sum())
            tot += io.numel()
        return same / max(tot, 1.0)

    # per-chunk budget for the gate/up Hessians of a layer's experts (fp32); wider layers are done in chunks
    HGU_CHUNK_BYTES = 4 << 30

    @torch.no_grad()
    def _hessians(self, h, norm_fn, routing_fn, Wg, Wu, sig_gu, sig_d, E, f, gu=True):
        """Per-expert input second moments (rotated bases): (Hgu [E, d, d], Hd [E, f, f], routed counts, sum of
        squared routing weights, gu_pool). gu=False skips Hgu (None) and instead returns gu_pool, the pooled mean
        sum_e S_e / sum_e n_e that _hgu_chunk needs (each token is routed to idx.shape[1] distinct experts)."""
        dev, d = self.dev, self.arch.hidden
        Hgu = torch.zeros(E, d, d, device=dev) if gu else None
        Spool = None if gu else torch.zeros(d, d, device=dev)
        Hd = torch.zeros(E, f, f, device=dev)
        cnt = torch.zeros(E, dtype=torch.float64)
        g2 = torch.zeros(E, dtype=torch.float64)
        chunk = int(max(2048, min(32768, 2 ** 27 // max(f, d))))   # [tokens, f] fp32 intermediates <= ~512 MB
        for s in range(0, self.N, chunk):
            xn = norm_fn(h[s : s + chunk])
            xr = had.fwd_t(xn, sig_gu)
            if routing_fn is None:
                Hgu[0] += xr.T @ xr
                a = F.silu(xn @ Wg[0].T) * (xn @ Wu[0].T)
                ar = had.fwd_t(a, sig_d)
                Hd[0] += ar.T @ ar
                cnt[0] += xn.shape[0]
                g2[0] += xn.shape[0]
                continue
            idx, w = routing_fn(xn)
            flat = idx.reshape(-1)
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=E).tolist()
            tok = order // idx.shape[1]
            wf = w.reshape(-1)[order]
            if Spool is not None:
                Spool += (xr.T @ xr) * idx.shape[1]
            p = 0
            for e, c in enumerate(counts):
                if c == 0:
                    continue
                te = tok[p : p + c]
                if Hgu is not None:
                    xe = xr[te]
                    Hgu[e] += xe.T @ xe
                xo = xn[te]
                a = F.silu(xo @ Wg[e].float().T) * (xo @ Wu[e].float().T)
                ar = had.fwd_t(a, sig_d)
                Hd[e] += ar.T @ ar
                cnt[e] += c
                g2[e] += float(wf[p : p + c].pow(2).sum())
                p += c
        from . import ldlq as _ldlq
        n0 = self.cfg.hess_shrink if routing_fn is not None else 0.0
        pool = None
        if Hgu is not None:
            _ldlq.shrink_to_pool(Hgu, cnt.tolist(), n0)
        else:
            pool = Spool / max(float(cnt.sum()), 1.0)
        _ldlq.shrink_to_pool(Hd, cnt.tolist(), n0)
        return Hgu, Hd, cnt.numpy(), g2.numpy(), pool

    @torch.no_grad()
    def _hgu_chunk(self, h, norm_fn, routing_fn, sig_gu, C, cnt, pool):
        """Gate/up input Hessians [len(C), d, d] of the experts in C only (one pass over the tokens), shrunk to the
        layer's pooled mean exactly as _hessians does for all experts at once."""
        dev, d = self.dev, self.arch.hidden
        E = len(cnt)
        lut = torch.full((E,), -1, dtype=torch.long, device=dev)
        lut[torch.tensor(C, device=dev)] = torch.arange(len(C), device=dev)
        H = torch.zeros(len(C), d, d, device=dev)
        chunk = int(max(2048, min(32768, 2 ** 27 // max(self.arch.moe_intermediate, d))))
        for s in range(0, self.N, chunk):
            xn = norm_fn(h[s : s + chunk])
            xr = had.fwd_t(xn, sig_gu)
            idx, _ = routing_fn(xn)
            li = lut[idx.reshape(-1)]
            tok = torch.arange(li.numel(), device=dev) // idx.shape[1]
            keep = li >= 0
            li, tok = li[keep], tok[keep]
            order = torch.argsort(li, stable=True)
            li, tok = li[order], tok[order]
            p = 0
            for j, c in enumerate(torch.bincount(li, minlength=len(C)).tolist()):
                if c:
                    xe = xr[tok[p : p + c]]
                    H[j] += xe.T @ xe
                    p += c
        from . import ldlq as _ldlq
        _ldlq.shrink_to_pool(H, [cnt[e] for e in C], self.cfg.hess_shrink, Hbar=pool)
        return H

    def _orig_mlp_fn(self, Wg, Wu, Wd, moe, routing_fn):
        arch = self.arch

        def fn(xn):
            if not moe:
                return (F.silu(xn @ Wg[0].T) * (xn @ Wu[0].T)) @ Wd[0].T
            lw = {"experts_gate": Wg, "experts_up": Wu, "experts_down": Wd}
            return arch.moe(lw, xn, routing=routing_fn(xn)).float()

        return fn

    def _diag_tokens(self) -> int:
        """Tokens for the per-layer error diagnostics: 65536 at hidden 2048, fewer for wider models."""
        return int(min(65536, 2 ** 27 // max(self.arch.hidden, 2048)))

    @torch.no_grad()
    def _mlp_err(self, mlp, orig_fn, h, norm_fn, routing_fn, max_tokens=None):
        """Local relative error of the compressed MLP vs the original MLP on the same inputs."""
        n = min(self.N, max_tokens or self._diag_tokens())
        num = den = 0.0
        for s in range(0, n, 16384):
            xn = norm_fn(h[s : min(n, s + 16384)])
            yo = orig_fn(xn)
            yc = mlp(xn, routing_fn(xn) if routing_fn is not None else None)
            num += float((yc - yo).pow(2).sum())
            den += float(yo.pow(2).sum())
        return num / max(den, 1e-20)

    @torch.no_grad()
    def _wmean(self, e2: torch.Tensor, w):
        return float((e2 * w).mean() if w is not None else e2.mean())

    @torch.no_grad()
    def _wmean_diff(self, a: torch.Tensor, b: torch.Tensor, w, chunk: int = 32768) -> float:
        """(Weighted) mean of (a - b)^2 over [N, d], in chunks (at once it was ~20 GB of fp32 temporaries on the
        27B's 262k x 5120 streams)."""
        tot = 0.0
        for s in range(0, a.shape[0], chunk):
            e2 = (a[s : s + chunk].float() - b[s : s + chunk].float()).pow(2)
            tot += float((e2 * w).sum() if w is not None else e2.sum())
        return tot / (a.shape[0] * a.shape[1])

    def _seq_batch(self) -> int:
        """Calibration sequences per block-forward batch: ~8192 tokens at hidden 2048, fewer for wider models."""
        return max(1, (8192 * 2048 // max(self.arch.hidden, 2048)) // self.T)

    @torch.no_grad()
    def _block_err(self, mlp, h, target, norm_fn, routing_fn, denom, w=None, res_fn=None, max_tokens=None):
        """(Optionally Fisher-weighted) block output error relative to the block's own update."""
        n = min(self.N, max_tokens or self._diag_tokens())
        tot = 0.0
        for s in range(0, n, 16384):
            hb = h[s : min(n, s + 16384)]
            xn = norm_fn(hb)
            y = mlp(xn, routing_fn(xn) if routing_fn is not None else None)
            y = hb + y if res_fn is None else res_fn(hb, y)
            e2 = (y - target[s : min(n, s + 16384)].float()).pow(2)
            tot += float((e2 * w).sum() if w is not None else e2.sum())
        return tot / (n * target.shape[1]) / max(denom, 1e-20)

    @torch.no_grad()
    def _est_kld(self, l, x_comp, x_orig, max_tokens=65536):
        """Running estimate of the final KLD caused by the drift so far: 1/2 E[sum_d F_dd dx_d^2] with the
        diagonal Fisher F of the residual stream after block l (from the sensitivity pass)."""
        if self.fstats is None:
            return None
        g = torch.tensor(self.fstats["layers"][l]["gout2"], dtype=torch.float32, device=self.dev)
        n = min(self.N, max_tokens)
        tot = 0.0
        for s in range(0, n, 16384):
            dx = x_comp[s : min(n, s + 16384)].float() - x_orig[s : min(n, s + 16384)].float()
            tot += float((dx.pow(2) * g).sum())
        return 0.5 * tot / n

    def _write_layer(self, l, lw, attn_q, mlp, enc, alloc, tier_of, ranks, moe, E, usage, signs, mix_enc=None):
        arch, cfg = self.arch, self.cfg
        p = arch.layer_prefix(l)
        ram, ssd = {}, {}
        mix_enc = mix_enc or {}
        meta_mixer = {}
        mix_bits = mix_w = 0.0
        for spec in arch.attn_specs(l):
            base = spec.name[: -len(".weight")]
            if spec.proj in mix_enc:
                me = mix_enc[spec.proj]
                ram[base + ".codes"] = np.ascontiguousarray(me["codes"]).reshape(-1)
                ram[base + ".code_off"] = np.zeros(1, np.uint32)
                ram[base + ".kbits"] = np.array([me["k"]], np.uint32)
                ram[base + ".scale"] = me["scale"].cpu().numpy().astype(np.float16)[None]
                ram[base + ".sig_in"] = me["sig_in"].cpu().numpy().astype(np.float16)
                ram[base + ".sig_out"] = me["sig_out"].cpu().numpy().astype(np.float16)
                meta_mixer[spec.proj] = dict(m=me["m"], n=me["n"], rank=0, k=[int(me["k"])], encoding="lbnl")
                mix_bits += lbnl.bits_per_weight(me["m"], me["n"], me["k"], 0) * me["m"] * me["n"]
                mix_w += me["m"] * me["n"]
                continue
            wq, sc, bi = attn_q[spec.proj]
            ram[base + ".weight"], ram[base + ".scales"], ram[base + ".biases"] = wq, sc, bi
        for n_ in arch.small_tensors(l):
            key = n_.split(p)[1]
            if key in lw:
                ram[n_] = affine.fp16(lw[key])
        for n_ in arch.int_tensors(l):
            ram[n_] = self.ck.get(n_).numpy()
        if moe:
            ram[arch.router_spec(l).name] = affine.fp16(lw["router"])
        mp = p + ("mlp.experts." if moe else "mlp.")
        ram_experts = [e for e in range(E) if self.variant_tier_where(tier_of[e], moe) == "ram"]
        slot = np.full(E, -1, dtype=np.int32)
        for i, e in enumerate(ram_experts):
            slot[e] = i
        ram[mp + "slot"] = slot
        total_bits = 0.0
        total_w = 0
        nbytes = 0
        groups = {"gate": mlp.gate, "up": mlp.up, "down": mlp.down}
        meta_proj = {}
        for proj, g in groups.items():
            m_, n_ = g.raw.shape[1], g.raw.shape[2]
            r = ranks[proj]
            q = mp + proj + "."
            ram[q + "sig_in"] = g.sig_in.cpu().numpy().astype(np.float16)
            ram[q + "sig_out"] = g.sig_out.cpu().numpy().astype(np.float16)
            scale = g.scale.detach().cpu().numpy().astype(np.float16)
            if r > 0:
                sU = lb.pack_signs(g.U.detach().cpu().numpy())        # [E, m, r/32]
                sV = lb.pack_signs(g.V.detach().cpu().numpy())        # [E, r, n/32]
                u1 = g.u1.detach().cpu().numpy().astype(np.float16)
                mid = g.mid.detach().cpu().numpy().astype(np.float16)
                v2 = g.v2.detach().cpu().numpy().astype(np.float16)
            flat, offs, kb = [], np.zeros(len(ram_experts), dtype=np.uint32), np.zeros(len(ram_experts), dtype=np.uint32)
            off = 0
            for i, e in enumerate(ram_experts):
                c = enc[proj][e]["codes"]
                flat.append(c.reshape(-1))
                offs[i] = off
                kb[i] = enc[proj][e]["k"]
                off += c.size
            ram[q + "codes"] = np.concatenate(flat) if flat else np.zeros(1, np.uint32)
            ram[q + "code_off"] = offs
            ram[q + "kbits"] = kb
            sl = np.array(ram_experts, dtype=np.int64)
            ram[q + "scale"] = scale[sl] if len(sl) else np.zeros((0, m_), np.float16)
            if r > 0:
                ram[q + "sU"], ram[q + "sV"] = sU[sl], sV[sl]
                ram[q + "u1"], ram[q + "mid"], ram[q + "v2"] = u1[sl], mid[sl], v2[sl]
            for e in range(E):
                k = enc[proj][e]["k"]
                total_bits += lbnl.bits_per_weight(m_, n_, k, r) * m_ * n_
                total_w += m_ * n_
                if slot[e] < 0:
                    s = f"L{l}.E{e}.{proj}."
                    ssd[s + "codes"] = enc[proj][e]["codes"]
                    ssd[s + "kbits"] = np.array([k], dtype=np.uint32)
                    ssd[s + "scale"] = scale[e]
                    if r > 0:
                        ssd[s + "sU"], ssd[s + "sV"] = sU[e], sV[e]
                        ssd[s + "u1"], ssd[s + "mid"], ssd[s + "v2"] = u1[e], mid[e], v2[e]
            meta_proj[proj] = dict(m=m_, n=n_, rank=r, k=[int(enc[proj][e]["k"]) for e in range(E)])
        meta = dict(
            layer=l, moe=moe, num_experts=E, slot=slot.tolist(), usage=[float(u) for u in usage],
            tier=[self.variant_tier_where(t, moe) for t in tier_of], proj=meta_proj,
            attn=dict(encoding="affine", bits=cfg.other_bits, group_size=cfg.group_size),
        )
        if meta_mixer:
            meta["mixer"] = meta_mixer        # token-mixer projections coded like a 1-expert group (no base)
        total_bits += mix_bits
        total_w += mix_w
        lp = self.rd / "layers" / f"layer_{l:03d}"
        st_save(ram, str(lp) + ".ram.safetensors")
        if ssd:
            st_save(ssd, str(lp) + ".ssd.safetensors")
        Path(str(lp) + ".json").write_text(json.dumps(meta))
        nbytes = sum(v.nbytes for v in ram.values()) + sum(v.nbytes for v in ssd.values())
        return nbytes, total_bits / max(1, total_w), meta

    def variant_tier_where(self, ti, moe):
        if not moe:
            return "ram"
        return self.variant.tiers[ti].where

    # ------------------------------------------------------------------ pack
    def pack(self):
        cfg, arch, em = self.cfg, self.arch, self.em
        em.emit("stage", stage="pack", layer=None, message="assembling model directory")
        md = self.rd / "model"
        md.mkdir(exist_ok=True)
        top = {}
        eb, hb = cfg.embed_head_bits(arch.tie_embeddings)
        emb = self.ck.get(arch.embed_name, torch.float32, "cpu")
        (wq, sc, bi), _ = affine.quantize(emb, eb, cfg.group_size)
        top["model.embed_tokens.weight"], top["model.embed_tokens.scales"], top["model.embed_tokens.biases"] = wq, sc, bi
        del emb
        if not arch.tie_embeddings:
            head = self.ck.get(arch.lm_head_name, torch.float32, "cpu")
            (wq, sc, bi), _ = affine.quantize(head, hb, cfg.group_size)
            top["lm_head.weight"], top["lm_head.scales"], top["lm_head.biases"] = wq, sc, bi
            del head
        for n_ in arch.final_names().values():
            top[n_] = affine.fp16(self.ck.get(n_, torch.float32, "cpu"))
        st_save(top, str(md / "model.safetensors"))
        layers_meta = []
        ssd_all = {}
        files = ["model.safetensors"]
        for l in range(arch.n_layers):
            lp = self.rd / "layers" / f"layer_{l:03d}"
            dst = md / f"layer_{l:03d}.safetensors"
            if dst.exists():
                dst.unlink()
            try:
                os.link(str(lp) + ".ram.safetensors", dst)
            except OSError:
                shutil.copy(str(lp) + ".ram.safetensors", dst)
            files.append(dst.name)
            layers_meta.append(json.loads(Path(str(lp) + ".json").read_text()))
            sp = Path(str(lp) + ".ssd.safetensors")
            if sp.exists():
                ssd_all.update(st_load(str(sp)))
        if ssd_all:
            st_save(ssd_all, str(md / "ssd_tier.safetensors"))
        for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"):
            src = Path(cfg.model) / fn
            if src.exists():
                shutil.copy(src, md / fn)
        st = self.state()
        bits = [st.get("layers", {}).get(str(l), {}).get("bits_avg", 0) for l in range(arch.n_layers)]
        meta = dict(
            format="littlebit-nl", version=FORMAT_VERSION, arch=arch.model_type, variant=cfg.variant,
            source_model=str(cfg.model),
            trellis=dict(L=cfg.L, code="3inst", chunk=tr.CHUNK, tile_rows=tr.TILE_ROWS, v2_for_k=[2],
                         code_std=tr.code_std(cfg.L)),
            other=dict(encoding="affine", bits=cfg.other_bits, group_size=cfg.group_size),
            embed=dict(encoding="affine", bits=eb, group_size=cfg.group_size),
            lm_head=dict(encoding="tied" if arch.tie_embeddings else "affine", bits=hb,
                         group_size=cfg.group_size),
            hadamard=dict(construction="paley-kron-sylvester", note="W' = (Hm diag(tau)) W (Hn diag(sigma))^T"),
            files=dict(ram=files, ssd="ssd_tier.safetensors" if ssd_all else None),
            layers=layers_meta,
            config=asdict(cfg),
            avg_bits_experts=float(np.mean(bits)) if bits else None,
        )
        if any(arch.external_lw(self.ck, l) for l in range(arch.n_layers)):
            meta["external_source"] = str(Path(cfg.model).resolve())   # n-gram table read from here (SSD, BF16)
        (md / "littlebit_nl.json").write_text(json.dumps(meta, indent=1))
        disk = sum(f.stat().st_size for f in md.glob("*.safetensors"))
        ssd_b = (md / "ssd_tier.safetensors").stat().st_size if ssd_all else 0
        return dict(model_dir=str(md), disk_gb=disk / 1e9, ram_gb=(disk - ssd_b) / 1e9)


def compress(cfg: CompressConfig, em: Emitter, run_id: str | None = None, resume: bool = False,
             max_layers: int | None = None) -> int:
    """max_layers (resume only): override the saved config's --max-layers for this invocation, e.g. one layer per
    process (MPS memory grows across layers inside one process: 58 -> 63 GB footprint on the 27B's first two
    layers, vs 44 GB for a layer in a fresh process)."""
    runs.RUNS.mkdir(parents=True, exist_ok=True)
    if resume and run_id is None:
        cands = [r for r in runs.list_runs() if Path(r["model"] or "").name == Path(cfg.model).name
                 and r["variant"] == cfg.variant and r["status"] in ("paused", "failed")]
        if not cands:
            raise SystemExit("--resume: no paused/failed run found for this model/variant; pass --run-id")
        run_id = cands[-1]["run_id"]
    if run_id is None:
        run_id = runs.new_run_id(cfg.model)
    rd = runs.RUNS / run_id
    if resume:
        rj = runs.read_json(rd / "run.json")
        if rj is None:
            raise SystemExit(f"--resume: {rd} has no run.json")
        saved = dict(rj["config"])
        saved.setdefault("alloc", "proxy")
        saved.setdefault("ft_weight", "mse")
        saved.setdefault("code_mixer", False)       # runs from before token-mixer coding
        cfg = CompressConfig(**{k: v for k, v in saved.items() if k in CompressConfig.__dataclass_fields__})
        if max_layers is not None:
            cfg.max_layers = max_layers
        st = runs.read_state(rd) or {}
        if st.get("status") == "done":
            em.log("run already done")
            return 0
    rd.mkdir(parents=True, exist_ok=True)
    em.attach_run(rd)
    runs.clear_pause(rd)
    ck = Checkpoint(cfg.model)
    if not ck.complete():
        raise SystemExit(f"checkpoint incomplete, missing: {[str(p.name) for p in ck.missing_files()][:5]}")
    arch = get_arch(ck.config)
    runs.write_run_json(rd, dict(run_id=run_id, model=str(cfg.model), variant=cfg.variant, num_layers=arch.n_layers,
                                 created=time.time(), config=asdict(cfg), format_version=FORMAT_VERSION))
    em.emit("run_started", run_id=run_id, model=str(cfg.model), variant=cfg.variant, num_layers=arch.n_layers,
            config=asdict(cfg))
    em.start_memory_monitor(5.0, rd)
    comp = Compressor(cfg, rd, em, resume)
    try:
        out = comp.run()
    except Paused as p:
        layer = int(p.args[0])
        runs.clear_pause(rd)
        comp.save_state(status="paused", stage="paused")
        em.emit("paused", run_id=run_id, layer=layer)
        return 0
    except BaseException as e:
        comp.save_state(status="failed", error=repr(e))
        raise
    finally:
        em.stop_memory_monitor()
    if out is None:
        em.emit("paused", run_id=run_id, layer=comp.state().get("layers_done", 0))
        return 0
    em.emit("run_done", run_id=run_id, seconds=round(out["seconds"], 1), model_dir=out["model_dir"],
            disk_gb=round(out["disk_gb"], 3), ram_gb=round(out["ram_gb"], 3))
    return 0
