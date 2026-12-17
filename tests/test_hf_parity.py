"""Our streamed fp32 forward (arch.py) matches Hugging Face transformers on tiny dense and MoE checkpoints."""
import numpy as np
import pytest
import torch

from snug.evaluate import stream_hidden
from snug.events import Emitter

from conftest import make_tiny_model


class Quiet(Emitter):
    def _human(self, ev):
        pass


@pytest.mark.parametrize("moe", [False, True])
def test_stream_hidden_matches_transformers(tmp_path, moe):
    transformers = pytest.importorskip("transformers")
    path = make_tiny_model(tmp_path / "m", moe=moe, vocab_size=512, num_hidden_layers=2)
    tokens = np.random.default_rng(0).integers(0, 512, size=(2, 32)).astype(np.int32)
    ours = torch.from_numpy(stream_hidden(str(path), tokens, Quiet(), device="cpu")).double()
    hf = transformers.AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    hf.eval()
    with torch.no_grad():
        out = hf(torch.from_numpy(tokens.astype(np.int64)), output_hidden_states=True)
    ref = out.hidden_states[-1].double()   # after the final norm
    rel = float((ours - ref).norm() / ref.norm())
    assert rel < 1e-4, rel
