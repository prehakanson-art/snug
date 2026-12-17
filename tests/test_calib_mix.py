"""Mixed-domain calibration / eval sets: right shapes, every domain present, no calibration/eval overlap."""
from pathlib import Path

import numpy as np
import pytest

from snug import calib

REPO = Path(__file__).resolve().parent.parent
TOK = REPO / "models" / "Qwen3-0.6B"


@pytest.mark.skipif(not all((calib.DATA / f"{d}_docs.json").exists() for d in calib.DOMAINS) or not TOK.exists(),
                    reason="domain data not downloaded")
def test_mix_sets_disjoint():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOK))
    ct = calib.calibration_tokens(tok, 12 * 512, 512, "mix", seed=0)
    et, labels = calib.eval_tokens(tok, 10 * 512, 512, "mix")
    assert ct.shape == (12, 512) and et.shape == (10, 512)
    assert set(labels) == {"wikitext2", *calib.DOMAINS}
    seen = {row[i : i + 32].tobytes() for row in ct for i in range(0, 512 - 32, 16)}
    assert not any(row[i : i + 32].tobytes() in seen for row in et for i in range(0, 512 - 32, 32))
    assert "<|im_start|>" in calib.domain_text("chat", "eval", tok)[:200]
