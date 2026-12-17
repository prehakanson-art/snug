import numpy as np
import pytest

from snug import plan as P
from snug.arch import get_arch, tiny_moe_config


def test_allocation_meets_budget_and_prefers_important():
    rng = np.random.default_rng(0)
    units = [P.Unit(("e", i), 768, 2048, float(w), rank=128) for i, w in enumerate(rng.lognormal(0, 1.5, 200))]
    for avg in (3.1, 3.5, 4.0):
        a = P.allocate(units, avg)
        used = sum(u.bits(a[u.key]) * u.numel for u in units) / sum(u.numel for u in units)
        assert used <= avg + 1e-9
        assert used > avg - 0.5  # granularity: one k step on few units
        # importance-monotone: mean weight of the 4-bit units >= 2-bit units
        w4 = [u.weight for u in units if a[u.key] == 4]
        w2 = [u.weight for u in units if a[u.key] == 2]
        if w4 and w2:
            assert np.mean(w4) > np.mean(w2)


def test_tier_assignment():
    usage = list(np.linspace(0.1, 1.0, 10))
    v = P.get_variant("B")
    t = P.assign_tiers(usage, v)
    assert sum(1 for x in t if x == 1) == 2  # coldest 20% on SSD
    assert t[0] == 1 and t[1] == 1 and t[9] == 0
    assert P.get_variant("A").avg_expert_bits == pytest.approx(3.1)
    assert P.get_variant("B").avg_expert_bits == pytest.approx(0.8 * 3.5 + 0.2 * 4.0)
    assert P.get_variant("C").avg_expert_bits == pytest.approx(4.25)


def test_plan_numbers_tiny_moe():
    cfg = tiny_moe_config(num_hidden_layers=4, num_experts=64, num_experts_per_tok=4, hidden_size=2048,
                          moe_intermediate_size=768, vocab_size=32000, head_dim=128, num_attention_heads=16)
    arch = get_arch(cfg)
    pc = arch.param_counts()
    per_expert = 3 * cfg["hidden_size"] * cfg["moe_intermediate_size"]
    assert pc["experts"] == 4 * 64 * per_expert
    assert pc["experts_active"] == 4 * 4 * per_expert

    class CK:
        def disk_bytes(self):
            return 0

    a = P.plan_model(arch, CK(), P.get_variant("A"))
    b = P.plan_model(arch, CK(), P.get_variant("B"))
    c = P.plan_model(arch, CK(), P.get_variant("C"))
    assert a["ssd_tier_gb"] == 0 and b["ssd_tier_gb"] > 0 and c["ssd_tier_gb"] > b["ssd_tier_gb"]
    exp_a = pc["experts"] * 3.1 / 8 / 1e9
    assert a["disk_gb"] == pytest.approx(exp_a + (pc["attn"] + pc["embed"] + pc["lm_head"]) * 8.5 / 8 / 1e9, abs=0.01)
    assert c["disk_gb"] > b["disk_gb"] > a["disk_gb"]
    assert a["est_tok_s"][0] < a["est_tok_s"][1]
    for p in (a, b, c):
        for key in ("variant", "avg_bits_experts", "avg_bits_other", "ram_gb", "disk_gb", "ssd_tier_gb", "est_tok_s",
                    "notes"):
            assert key in p


def test_global_allocation_budget_and_order():
    from snug import sensitivity as sens

    rng = np.random.default_rng(0)
    m, n = 256, 128
    layers = []
    for l in range(6):
        L = dict(E=4, moe=True, count=[100.0, 50.0, 30.0, 20.0], m={"gate": m, "up": m, "down": n},
                 n={"gate": n, "up": n, "down": m}, w2={}, ldl={}, S={})
        for p in sens.PROJS:
            L["w2"][p] = [1.0] * 4
            L["ldl"][p] = [1.0] * 4
            L["S"][p] = list(10.0 ** rng.uniform(-2, 2, size=4))
        layers.append(L)
    stats = dict(N=200, layers=layers)
    v = P.get_variant("B")
    alloc, tier_of, pred, co = sens.global_allocation(stats, v, {"gate": 0, "up": 0, "down": 0}, 1.0)
    for ti, t in enumerate(v.tiers):
        keys = [k for k in alloc if tier_of[k[0]][k[1]] == ti]
        units = [P.Unit(k, layers[k[0]]["m"][k[2]], layers[k[0]]["n"][k[2]], 0) for k in keys]
        used = sum(u.bits(alloc[u.key]) * u.numel for u in units) / sum(u.numel for u in units)
        assert used <= t.bits + 1e-9 and used > t.bits - 0.5
        # within a tier, a more sensitive tensor never gets fewer bits than a less sensitive same-shape one
        for a in keys:
            for b in keys:
                if a[2] == b[2] and co[a] > co[b]:
                    assert alloc[a] >= alloc[b]
    assert pred > 0


def test_shrink_to_pool():
    import torch

    from snug.ldlq import shrink_to_pool

    g = torch.Generator().manual_seed(0)
    X = [torch.randn(c, 8, generator=g) for c in (50, 3, 0)]
    S = torch.stack([x.T @ x if len(x) else torch.zeros(8, 8) for x in X])
    cnt = [50, 3, 0]
    plain = shrink_to_pool(S.clone(), cnt, 0.0)
    assert torch.allclose(plain[0], S[0] / 50) and torch.allclose(plain[2], torch.eye(8))
    Hbar = S.sum(0) / 53
    sh = shrink_to_pool(S.clone(), cnt, 100.0)
    assert torch.allclose(sh[1], (S[1] + 100 * Hbar) / 103, atol=1e-6)
    assert torch.allclose(sh[2], Hbar, atol=1e-6)            # unused expert -> pooled statistics, not identity


def test_layer_mult_moves_bits():
    from snug import plan as P
    from snug import sensitivity as sens

    L = dict(E=1, moe=False, count=[100], m=dict(gate=64, up=64, down=32), n=dict(gate=32, up=32, down=64),
             S={p: [1.0] for p in ("gate", "up", "down")}, w2={p: [1.0] for p in ("gate", "up", "down")},
             ldl={p: [1.0] for p in ("gate", "up", "down")})
    st = dict(N=100, layers=[dict(L), dict(L)])
    var = P.get_variant("A")
    ranks = dict(gate=0, up=0, down=0)
    k = lambda a, l: sum(a[(l, 0, p)] for p in ("gate", "up", "down"))
    a0, _, _, c0 = sens.global_allocation(st, var, ranks, 1.0, layer_mult={0: 30.0})
    a1, _, _, _ = sens.global_allocation(st, var, ranks, 1.0, layer_mult={1: 30.0})
    assert k(a0, 0) > k(a0, 1) and k(a1, 1) > k(a1, 0)      # the weighted layer gets the bits, either way round
    assert c0[(0, 0, "gate")] == 30.0 * c0[(1, 0, "gate")]
