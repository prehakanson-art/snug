"""Affine-quantised token mixers next to a packed model (a decode-speed option).

LittleBit-NL codes the token-mixer linears (DeltaNet in_proj_qkv / in_proj_z / out_proj, attention q/k/v/o) with the
trellis like the experts. On Qwen3.8-Flash-Next those are 2.67B weights at 5 bits, read every token, and the trellis
decode makes them as slow as all 11 routed experts together (~28 ms of ~75 ms per token on an M1 Max). MLX's
affine quantized_matmul reads them at memory bandwidth instead.

``pack`` re-quantises the mixer linears from the ORIGINAL checkpoint (MLX affine, ``bits`` / ``group_size``) into
``mixer_affine.safetensors``. ``LBNLModel`` then uses them in place of the coded mixers (the coded ones are never
loaded), so the extra memory is the difference: on Flash-Next 6-bit g64 is 2.17 GB vs 1.67 GB coded (+0.5 GB).
Note the experts were fine-tuned against the coded mixers' outputs, so measure quality with the swap.
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx

MIXER_FILE = "mixer_affine.safetensors"


def pack(source_dir, model_dir, bits: int = 6, group_size: int = 64, em=None) -> Path:
    import json

    import torch

    from ..arch import get_arch
    from ..ckpt import Checkpoint

    ck = Checkpoint(source_dir)
    arch = get_arch(ck.config)
    meta = json.loads((Path(model_dir) / "littlebit_nl.json").read_text())
    out = {}
    for l in range(arch.n_layers):
        coded = meta["layers"][l].get("mixer", {})
        for spec in arch.attn_specs(l):
            if spec.proj not in coded:
                continue
            base = spec.name[: -len(".weight")]
            w = mx.array(ck.get(spec.name, torch.float32).numpy()).astype(mx.float16)
            q, s, b = mx.quantize(w, group_size=group_size, bits=bits)
            out[base + ".weight"], out[base + ".scales"], out[base + ".biases"] = q, s.astype(mx.float16), \
                b.astype(mx.float16)
            mx.eval(out[base + ".weight"], out[base + ".scales"], out[base + ".biases"])
        if em is not None:
            em.emit("progress", stage="mixer_affine", layer=l, done=l + 1, total=arch.n_layers)
    if not out:
        raise ValueError("this model's token mixers aren't LittleBit-coded: nothing to replace")
    p = Path(model_dir) / MIXER_FILE
    mx.save_safetensors(str(p), out, metadata=dict(bits=str(bits), group_size=str(group_size),
                                                   source=str(source_dir)))
    return p
