import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from snug.arch import get_arch, tiny_moe_config

REPO = Path(__file__).resolve().parent.parent
# a Qwen tokenizer for the tiny test models: $SNUG_TEST_TOKENIZER, this repo's models/, or the sibling project
TOKENIZER_DIRS = [Path(p) for p in (os.environ.get("SNUG_TEST_TOKENIZER"),) if p] + [
    REPO / "models" / "Qwen3-0.6B", REPO.parent / "littlebit-mac" / "models" / "Qwen3-0.6B",
    Path.home() / "Documents" / "littlebits" / "littlebit-mac" / "models" / "Qwen3-0.6B"]

# tests that exercise the MLX / Metal runtime only run where MLX exists (Apple Silicon)
try:
    import mlx.core  # noqa: F401

    collect_ignore = []
except Exception:
    collect_ignore = ["test_binary_kernel.py", "test_fused_decode.py", "test_hadamard.py", "test_hc_kernels.py",
                      "test_hf_parity.py", "test_mtp.py", "test_pipeline.py", "test_qwen35.py", "test_qwen4exp.py",
                      "test_sensitivity.py", "test_trellis.py"]


def make_tiny_model(path: Path, moe: bool = True, seed: int = 0, **over) -> Path:
    """Random-weight tiny Qwen3(-MoE) checkpoint (bf16 safetensors + config + Qwen tokenizer if available)."""
    path.mkdir(parents=True, exist_ok=True)
    cfg = tiny_moe_config(**over)
    if not moe:
        cfg.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
        for k in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "norm_topk_prob",
                  "decoder_sparse_step", "mlp_only_layers"):
            cfg.pop(k, None)
    arch = get_arch(cfg)
    g = torch.Generator().manual_seed(seed)
    T = {}

    def rnd(*shape, std=0.02):
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    h = cfg["hidden_size"]
    T[arch.embed_name] = rnd(cfg["vocab_size"], h, std=0.5)
    T["lm_head.weight"] = rnd(cfg["vocab_size"], h, std=0.05)
    T[arch.final_norm_name] = torch.ones(h, dtype=torch.bfloat16)
    for i in range(cfg["num_hidden_layers"]):
        for s in arch.attn_specs(i):
            T[s.name] = rnd(s.out_features, s.in_features, std=0.05)
        for n in arch.small_tensors(i):
            T[n] = (1.0 + 0.1 * torch.randn(n_dim(n, cfg), generator=g)).to(torch.bfloat16)
        if arch.is_moe_layer(i):
            rs = arch.router_spec(i)
            T[rs.name] = rnd(rs.out_features, rs.in_features, std=0.1)
            for e in range(arch.n_experts):
                for s in arch.expert_specs(i, e):
                    T[s.name] = rnd(s.out_features, s.in_features, std=0.05)
        else:
            for s in arch.mlp_specs(i):
                T[s.name] = rnd(s.out_features, s.in_features, std=0.05)
    save_file(T, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg))
    tok_src = next((d for d in TOKENIZER_DIRS if (d / "tokenizer.json").exists()), REPO / "models" / "Qwen3-0.6B")
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (tok_src / fn).exists():
            shutil.copy(tok_src / fn, path / fn)
    return path


def n_dim(name, cfg):
    if "q_norm" in name or "k_norm" in name:
        return cfg["head_dim"]
    return cfg["hidden_size"]


@pytest.fixture(scope="session")
def tiny_moe(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("tiny_moe"), moe=True, vocab_size=151936)


@pytest.fixture()
def runs_dir(tmp_path, monkeypatch):
    from snug import runs

    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    return tmp_path / "runs"


def make_tiny_qwen35(path: Path, seed: int = 0, wrapped: bool = False, **over) -> Path:
    """Random-weight tiny Qwen3.5 (hybrid Gated DeltaNet + gated attention) built with transformers itself, so tensor
    names/shapes are authoritative. Norm weights are randomised (they init to 0 / 1), so the zero-centred (1 + w)
    handling is exercised. wrapped=True renames to the multimodal checkpoint layout (model.language_model.*,
    config {"model_type": "qwen3_5", "text_config": ...}) like the real Qwen3.8-27B."""
    transformers = pytest.importorskip("transformers")
    path.mkdir(parents=True, exist_ok=True)
    c = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=4,
             num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
             linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
             layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
             rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25,
                                  mrope_section=[3, 3, 2], mrope_interleaved=True),
             tie_word_embeddings=False, max_position_embeddings=4096, bos_token_id=1, eos_token_id=2)
    c.update(over)
    torch.manual_seed(seed)
    cfg = transformers.Qwen3_5TextConfig(**c)
    model = transformers.Qwen3_5ForCausalLM(cfg).float()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("embed_tokens.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif "norm" in name:
                p.add_(torch.randn(p.shape, generator=g) * 0.2)
            elif name.endswith("dt_bias"):
                p.copy_(torch.randn(p.shape, generator=g))
            elif name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(-2.0, 1.0, generator=g))
            elif p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    model.to(torch.bfloat16).save_pretrained(str(path), safe_serialization=True)
    if wrapped:
        from safetensors.torch import load_file, save_file

        files = sorted(path.glob("*.safetensors"))
        T = {}
        for f in files:
            T.update(load_file(str(f)))
            f.unlink()
        (path / "model.safetensors.index.json").unlink(missing_ok=True)
        T = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v for k, v in T.items()}
        save_file(T, str(path / "model.safetensors"))
        text = json.loads((path / "config.json").read_text())
        (path / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", architectures=[
            "Qwen3_5ForConditionalGeneration"], tie_word_embeddings=False, text_config=text)))
    tok_src = next((d for d in TOKENIZER_DIRS if (d / "tokenizer.json").exists()), REPO / "models" / "Qwen3-0.6B")
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (tok_src / fn).exists():
            shutil.copy(tok_src / fn, path / fn)
    return path
