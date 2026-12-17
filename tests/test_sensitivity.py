"""The Fisher sensitivity pass predicts the KLD caused by noise in a weight (second-order model)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from snug import hadamard as had
from snug import sensitivity as sens
from snug.arch import get_arch
from snug.ckpt import Checkpoint
from snug.evaluate import stream_hidden
from snug.events import Emitter

from conftest import make_tiny_model


class Quiet(Emitter):
    def _human(self, ev):
        pass


def _logits(ck, arch, tokens, layer_fn=None):
    h = stream_hidden(str(ck.dir), tokens, Quiet(), device="cpu", layer_fn=layer_fn)
    head = ck.get(arch.lm_head_name, torch.float32, "cpu")
    return torch.from_numpy(h).double() @ head.double().T


@pytest.mark.parametrize("moe", [False, True])
def test_fisher_predicts_noise_kld(tmp_path, moe):
    path = make_tiny_model(tmp_path / "m", moe=moe, vocab_size=512, num_hidden_layers=2)
    ck = Checkpoint(path)
    arch = get_arch(ck.config)
    tokens = np.random.default_rng(0).integers(0, 512, size=(8, 64)).astype(np.int32)
    N = tokens.size

    def signs(l, name, n):
        return torch.tensor(had.random_signs(n, l * 7 + len(name)))

    stats = sens.fisher_stats(ck, arch, tokens, torch.device("cpu"), Quiet(), signs, seed=0)
    L0 = stats["layers"][0]
    assert all(v > 0 for p in sens.PROJS for v in L0["S"][p] if v != 0)
    # inputs of layer-0 down (dense) / expert-0 down (MoE): mean ||x||^2 over routed tokens
    lw = arch.load_layer(ck, 0, "cpu", torch.float32)
    x = ck.get(arch.embed_name, torch.float32, "cpu")[torch.from_numpy(tokens.astype(np.int64))]
    cos, sin = arch.rope_cos_sin(tokens.shape[1], "cpu")
    with torch.no_grad():
        hn = arch.rms_norm(x, lw["input_layernorm.weight"], arch.rms_eps)
        h = x + arch.attention(lw, hn, cos, sin)
        xn = arch.rms_norm(h, lw["post_attention_layernorm.weight"], arch.rms_eps).reshape(-1, arch.hidden)
        if moe:
            idx, _ = arch.route(dict(router=lw["router"].half().float()), xn)
            sel = (idx == 0).any(-1)
            Wg, Wu, key = lw["experts_gate"][0], lw["experts_up"][0], "experts_down"
            xe = xn[sel]
        else:
            Wg, Wu, key = lw["mlp_gate"], lw["mlp_up"], "mlp_down"
            xe = xn
        a = F.silu(xe @ Wg.T) * (xe @ Wu.T)
        tr_h = float(a.pow(2).sum(-1).mean())
    S = L0["S"]["down"][0]
    # small enough that no routing decision flips (flips are a non-smooth effect the 2nd-order model omits)
    sigma = 0.005 * float(lw[key].std())
    pred = 0.5 * sigma ** 2 * S / N * tr_h
    # measured: average KL over a few noise draws
    ref = _logits(ck, arch, tokens)
    lr = ref - torch.logsumexp(ref, -1, keepdim=True)
    kls = []
    for d in range(3):
        g = torch.Generator().manual_seed(100 + d)

        def layer_fn(lw_, l):
            if l == 0:
                W = lw_[key]
                noise = torch.randn(W.shape[-2:], generator=g) * sigma
                if moe:
                    W = W.clone()
                    W[0] += noise
                else:
                    W = W + noise
                lw_[key] = W
            return lw_

        lp = _logits(ck, arch, tokens, layer_fn)
        lp = lp - torch.logsumexp(lp, -1, keepdim=True)
        kls.append(float((lr.exp() * (lr - lp)).sum(-1).mean()))
    meas = float(np.mean(kls))
    print(f"pred/meas ratio {pred / meas:.3f}")
    assert 0.5 < pred / meas < 2.0, (pred, meas)
