"""Bit allocation and size / RAM / speed estimates for LittleBit-NL variants.

Variants (expert = MoE expert linears; for dense models the MLP linears play that role):

* A: all experts in RAM, ~3.1 average expert bits/weight
* B: hot experts (~80%) at 3.5 bits in RAM + coldest (~20%) at 4.0 bits as an SSD tier
* C: 4.25 bits (~Q5-equivalent quality); ~70% of experts in RAM, coldest ~30% as an SSD tier

"Other" tensors (attention, embeddings, lm_head) are stored with MLX affine quantisation at
``other_bits`` (default 8, group 64 -> 8.5 effective bits); router and norms are fp16. Embeddings and lm_head
can take their own rates (``embed_bits`` / ``head_bits``, e.g. 4 / 6 for 16 GB Macs). Variant A's rate can be
set with ``bits`` (any average, e.g. 2.25).

Within a tier the per-tensor trellis rate k in {2,3,4,5} is chosen by a greedy marginal-gain
allocator minimising  sum_t w_t * D(k_t)  subject to the tier's bit budget, where D is the measured
trellis distortion (trellis.GAUSS_MSE) and w_t = usage(expert) * E[gate^2] * ||W_t||^2/numel * tr(H_t)/n
("Hessian-weighted error" proxy). Expert usage comes from calibration routing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import littlebit as lb
from . import trellis as tr

KS = (2, 3, 4, 5)


@dataclass
class Tier:
    frac: float
    bits: float
    where: str  # "ram" | "ssd"


@dataclass
class Variant:
    name: str
    tiers: list[Tier]
    other_bits: int = 8
    base_bits: float = 0.0
    notes: list[str] = field(default_factory=list)
    embed_bits: int | None = None   # None: other_bits
    head_bits: int | None = None    # None: other_bits (tied embeddings: embed_bits)

    @property
    def avg_expert_bits(self) -> float:
        return sum(t.frac * t.bits for t in self.tiers)


def get_variant(name: str, other_bits: int = 8, base_bits: float = 0.0, bits: float | None = None,
                embed_bits: int | None = None, head_bits: int | None = None) -> Variant:
    """bits: variant A's average rate instead of 3.1 (A only: B/C have fixed tier rates)."""
    name = name.upper()
    if bits is not None and name != "A":
        raise ValueError("a custom bit budget applies to variant A (all weights in RAM)")
    if bits is not None and not (min(KS) <= bits <= max(KS)):
        raise ValueError(f"bit budget {bits} outside the trellis rates {min(KS)}..{max(KS)}")
    if name == "A":
        tiers = [Tier(1.0, 3.1 if bits is None else float(bits), "ram")]
    elif name == "B":
        tiers = [Tier(0.8, 3.5, "ram"), Tier(0.2, 4.0, "ssd")]
    elif name == "C":
        tiers = [Tier(0.7, 4.25, "ram"), Tier(0.3, 4.25, "ssd")]
    else:
        raise ValueError(f"unknown variant {name}")
    return Variant(name, tiers, other_bits=other_bits, base_bits=base_bits, embed_bits=embed_bits,
                   head_bits=head_bits)


def embed_head_bits(other_bits: int, embed_bits: int | None, head_bits: int | None, tied: bool) -> tuple[int, int]:
    """(embedding bits, lm_head bits); a tied lm_head is the embedding table."""
    eb = other_bits if embed_bits is None else int(embed_bits)
    hb = eb if tied else (other_bits if head_bits is None else int(head_bits))
    return eb, hb


def affine_bits(bits: int, group: int = 64) -> float:
    return bits + 32.0 / group


# ----------------------------------------------------------------------------- allocation

@dataclass
class Unit:
    """One expert linear to allocate."""
    key: tuple
    m: int
    n: int
    weight: float
    rank: int = 0

    @property
    def numel(self) -> int:
        return self.m * self.n

    def bits(self, k: int) -> float:
        return k + 16.0 / self.n + lb.base_bits(self.m, self.n, self.rank)


def allocate(units: list[Unit], avg_bits: float, ks=KS) -> dict:
    """Greedy marginal-gain allocation. Returns {unit.key: k}. Average bits counted per weight."""
    if not units:
        return {}
    ks = sorted(ks)
    budget = avg_bits * sum(u.numel for u in units)
    alloc = {u.key: ks[0] for u in units}
    used = sum(u.bits(ks[0]) * u.numel for u in units)
    D = tr.GAUSS_MSE
    import heapq

    heap = []

    def push(u):
        k = alloc[u.key]
        i = ks.index(k)
        if i + 1 < len(ks):
            k2 = ks[i + 1]
            gain = u.weight * u.numel * (D[k] - D[k2])
            cost = (u.bits(k2) - u.bits(k)) * u.numel
            heapq.heappush(heap, (-gain / cost, id(u), u, k2, cost))

    for u in units:
        push(u)
    while heap:
        _, _, u, k2, cost = heapq.heappop(heap)
        if alloc[u.key] != ks[ks.index(k2) - 1]:
            continue
        if used + cost > budget + 1e-6:
            continue  # try cheaper/other upgrades
        alloc[u.key] = k2
        used += cost
        push(u)
    return alloc


def assign_tiers(usage: list[float], variant: Variant) -> list[int]:
    """Assign experts (by calibration usage, hottest first) to tiers. Returns tier index per expert."""
    E = len(usage)
    order = sorted(range(E), key=lambda e: -usage[e])
    tier_of = [0] * E
    pos = 0
    for ti, t in enumerate(variant.tiers):
        cnt = round(t.frac * E) if ti < len(variant.tiers) - 1 else E - pos
        for e in order[pos : pos + cnt]:
            tier_of[e] = ti
        pos += cnt
    return tier_of


# ----------------------------------------------------------------------------- whole-model plan

# measured on this M1 Max (Gweights/s) for batch-1 matvec kernels; see README / bench
TRELLIS_GWPS = 491.0
Q8_GWPS = 337.0
BW_GBPS = 370.0
SSD_GBPS = 5.0


def plan_model(arch, ck, variant: Variant, target_ram_gb: float | None = None, ctx: int = 4096,
               code_mixer: bool = True, hw=None) -> dict:
    # hw: a machine.Machine profile; None uses the M1 Max anchor constants (backward compatible)
    trellis_gwps = TRELLIS_GWPS if hw is None else hw.trellis_gwps
    q8_gwps = Q8_GWPS if hw is None else hw.q8_gwps
    bw_gbps = BW_GBPS if hw is None else hw.bw_gbps
    ssd_gbps = SSD_GBPS if hw is None else hw.ssd_gbps
    pc = arch.param_counts()
    notes = list(variant.notes)
    moe = arch.n_experts > 0
    ob = affine_bits(variant.other_bits)
    # rank-weighted base bits for a representative expert linear
    if moe:
        specs = arch.expert_specs(next(i for i in range(arch.n_layers) if arch.is_moe_layer(i)), 0)
    else:
        specs = arch.mlp_specs(0)
    rbits = []
    for s in specs:
        r = lb.base_rank(s.out_features, s.in_features, variant.base_bits)
        rbits.append(lb.base_bits(s.out_features, s.in_features, r))
    base_b = sum(rbits) / len(rbits)
    tiers = [Tier(t.frac, t.bits, t.where) for t in variant.tiers]
    if not moe:
        # dense: everything in RAM at the variant's average rate
        tiers = [Tier(1.0, variant.avg_expert_bits, "ram")]
        if len(variant.tiers) > 1:
            notes.append("dense model: no experts, SSD tier not applicable (all MLP weights in RAM)")
    coded_mix = arch.coded_mixer_params() if code_mixer else 0   # token-mixer linears coded like the MLP
    expert_params = (pc["experts"] if moe else pc["dense_mlp"]) + coded_mix
    eb, hb = embed_head_bits(variant.other_bits, variant.embed_bits, variant.head_bits, arch.tie_embeddings)
    other_q = pc["attn"] - coded_mix
    if coded_mix:
        notes.append(f"token-mixer linears ({coded_mix / 1e9:.2f}B params) LittleBit-NL coded at the same rate")
    other_fp16 = pc["router"] + (pc["dense_mlp"] if moe else 0)
    if moe and pc["dense_mlp"]:
        notes.append("dense/shared MLP layers in a MoE model are coded like experts at the RAM-tier rate")
    norms = arch.n_layers * 4 * arch.hidden
    other_bytes = other_q * ob / 8 + pc["embed"] * affine_bits(eb) / 8 + pc["lm_head"] * affine_bits(hb) / 8 \
        + (pc["router"] + norms) * 2
    if moe and pc["dense_mlp"]:
        other_bytes += pc["dense_mlp"] * tiers[0].bits / 8
    ram_expert = sum(t.frac * expert_params * t.bits / 8 for t in tiers if t.where == "ram")
    ssd_expert = sum(t.frac * expert_params * t.bits / 8 for t in tiers if t.where == "ssd")
    kv = 2 * arch.n_kv_layers * arch.n_kv * arch.head_dim * ctx * 2 + arch.state_bytes
    lru = 0.15 * ssd_expert
    ram = other_bytes + ram_expert + kv + lru + 0.4e9
    if target_ram_gb is not None and moe and ssd_expert > 0:
        # shift experts between tiers to meet the RAM target (tier bit rates kept)
        avail = target_ram_gb * 1e9 - (other_bytes + kv + 0.4e9)
        t_ram = tiers[0]
        t_ssd = tiers[-1]
        per_frac_ram = expert_params * t_ram.bits / 8
        frac = max(0.0, min(1.0, avail / (per_frac_ram + 0.15 * expert_params * t_ssd.bits / 8)))
        tiers = [Tier(frac, t_ram.bits, "ram"), Tier(1 - frac, t_ssd.bits, "ssd")]
        ram_expert = frac * per_frac_ram
        ssd_expert = (1 - frac) * expert_params * t_ssd.bits / 8
        lru = 0.15 * ssd_expert
        ram = other_bytes + ram_expert + kv + lru + 0.4e9
        notes.append(f"target RAM {target_ram_gb:.1f} GB -> {frac * 100:.0f}% of experts in RAM")
    elif target_ram_gb is not None and ram > target_ram_gb * 1e9:
        notes.append(f"does not fit target RAM {target_ram_gb:.1f} GB (needs {ram / 1e9:.1f} GB)")
    avg_exp = sum(t.frac * t.bits for t in tiers)
    disk = other_bytes + ram_expert + ssd_expert
    # decode speed: weights touched per token
    if moe:
        act_exp = pc["experts_active"]
    else:
        act_exp = pc["dense_mlp"]
    act_exp += coded_mix
    act_other = pc["attn"] - coded_mix + (pc["lm_head"] if not arch.tie_embeddings else pc["embed"])
    t_exp = act_exp / (trellis_gwps * 1e9) + act_exp * avg_exp / 8 / (bw_gbps * 1e9) * 0.25
    t_oth = act_other / (q8_gwps * 1e9)
    t_ideal = t_exp + t_oth
    hi = 0.6 / t_ideal
    lo = 0.25 / t_ideal
    if ssd_expert > 0:
        ssd_frac = sum(t.frac for t in tiers if t.where == "ssd")
        # coldest experts get a small share of routed tokens (~1/3 of their population share)
        miss_rate = 0.33 * ssd_frac * (1 - 0.15)
        bytes_per_expert = sum(s.out_features * s.in_features for s in specs) * tiers[-1].bits / 8
        t_ssd = arch.n_layers * arch.top_k * miss_rate * bytes_per_expert / (ssd_gbps * 1e9)
        lo = 1 / (1 / lo + t_ssd)
        hi = 1 / (1 / hi + t_ssd * 0.5)
        notes.append(f"SSD tier: est. {miss_rate * 100:.1f}% of expert reads miss the LRU cache "
                     f"(+{t_ssd * 1e3:.1f} ms/token at {ssd_gbps:.0f} GB/s)")
    notes.append(f"LittleBit base ~{base_b:.2f} b/w included in expert bits; trellis k in {{2,3,4,5}} mixed per tensor")
    notes.append(f"other tensors: affine g64, {variant.other_bits}-bit attention, {eb}-bit embeddings, {hb}-bit lm_head; "
                 "fp16 router/norms")
    return dict(
        variant=variant.name,
        avg_bits_experts=round(avg_exp, 3),
        avg_bits_other=round(ob, 3),
        ram_gb=round(ram / 1e9, 2),
        disk_gb=round(disk / 1e9, 2),
        ssd_tier_gb=round(ssd_expert / 1e9, 2),
        est_tok_s=[round(lo, 1), round(hi, 1)],
        notes=notes,
        tiers=[dict(frac=round(t.frac, 3), bits=t.bits, where=t.where) for t in tiers],
        base_bits=round(base_b, 3),
    )


def inspect_model(arch, ck) -> dict:
    pc = arch.param_counts()
    return dict(
        model=str(ck.dir),
        arch=(ck.config.get("architectures") or [arch.model_type])[0],
        params_total=pc["total"],
        params_active=pc["active"],
        num_layers=arch.n_layers,
        num_experts=arch.n_experts,
        experts_per_token=arch.top_k,
        hidden_size=arch.hidden,
        disk_gb=round(ck.disk_bytes() / 1e9, 2),
        complete=ck.complete(),
    )
