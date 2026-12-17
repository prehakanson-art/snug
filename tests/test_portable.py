"""Cross-platform pieces: portable decoders, PackedModel, torch runtime, verify, estimator, agent tools.

Nothing here needs MLX (MLX is only used, when present, as an extra cross-check)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from snug import affine
from snug import trellis as tr
from snug import trellis_torch as tt
from snug.events import Emitter


class Quiet(Emitter):
    def __init__(self):
        super().__init__(json_mode=False)
        self.events = []

    def emit(self, type_, **fields):
        self.events.append(dict(type=type_, **fields))

    def _human(self, ev):
        pass


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_torch_decode_bit_exact(k):
    rng = np.random.default_rng(k)
    m, n = 32, 128
    codes = rng.integers(0, 2**32, size=(m, n // 32, k), dtype=np.uint64).astype(np.uint32)
    ref = tr.decode_ref(codes, k)
    got = tt.decode(codes, k, m, n, dtype=torch.float32, row_chunk=8).numpy()
    assert np.array_equal(ref, got)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_affine_roundtrip(bits):
    w = np.random.default_rng(bits).standard_normal((8, 256)).astype(np.float32)
    wq, s, b = affine.quantize_np(w, bits, 64)
    assert wq.dtype == np.uint32 and wq.shape == (8, 256 * bits // 32)
    q = affine.unpack_bits(wq, bits, 256)
    assert np.array_equal(affine.pack_bits(q, bits), wq)
    d = affine.dequantize_np(wq, s, b, 64, bits)
    rel = ((d - w) ** 2).mean() / (w**2).mean()
    assert rel < {2: 0.25, 3: 0.05, 4: 0.012, 5: 0.003, 6: 8e-4, 8: 5e-5}[bits]
    try:
        import mlx.core as mx
    except Exception:
        return
    dm = np.array(mx.dequantize(mx.array(wq), mx.array(s), mx.array(b), group_size=64, bits=bits).astype(mx.float32))
    assert np.abs(d - dm).max() < 2e-3          # same layout as MLX (difference = MLX's fp16 arithmetic)


def _compress(model, tmp_path_factory, name, **kw):
    import snug.runs as R
    from snug.pipeline import CompressConfig, compress

    old = R.RUNS
    R.RUNS = tmp_path_factory.mktemp("runs_" + name)
    try:
        cfg = dict(model=str(model), variant="A", calib_tokens=1024, seq_len=128, calib_source="random", ft_steps=0,
                   base_bits=0.0, ft_batch=256, fisher_tokens=512)
        cfg.update(kw)
        assert compress(CompressConfig(**cfg), Quiet(), run_id=name) == 0
        return R.RUNS / name
    finally:
        R.RUNS = old


@pytest.fixture(scope="module")
def dense_run(tmp_path_factory):
    from conftest import make_tiny_model

    model = make_tiny_model(tmp_path_factory.mktemp("pdense"), moe=False, vocab_size=151936)
    if not (model / "tokenizer.json").exists():
        pytest.skip("no Qwen tokenizer available (set SNUG_TEST_TOKENIZER)")
    return _compress(model, tmp_path_factory, "pdense")


@pytest.fixture(scope="module")
def moe_run(tiny_moe, tmp_path_factory):
    if not (tiny_moe / "tokenizer.json").exists():
        pytest.skip("no Qwen tokenizer available (set SNUG_TEST_TOKENIZER)")
    # variant B: SSD tier + binary low-rank base -> every PackedModel code path
    return _compress(tiny_moe, tmp_path_factory, "pmoe", variant="B", base_bits=1.0)


def test_packed_model_matches_numpy_reference(moe_run):
    from snug.reference import decode_linear
    from snug.unpack import PackedModel

    pm = PackedModel(moe_run)
    cl = pm.coded_linears(0)
    assert any(c.base is not None for c in cl.values())
    for name, c in list(cl.items())[:6]:
        ref = decode_linear(c.codes, c.k, c.m, c.n, c.scale, c.sig_in, c.sig_out, c.L,
                            dict(c.base) if c.base is not None else None)
        got = c.dense()
        assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5, name


@pytest.mark.parametrize("runtime", ["torch", "torch-dense"])
def test_verify_dense_run(dense_run, runtime):
    from snug.verify import verify

    res = verify(dense_run, runtime=runtime, device="cpu", gen_tokens=12)
    bad = [c for c in res["checks"] if not c["passed"]]
    assert res["passed"], bad
    load = next(c for c in res["checks"] if c["name"] == "load")
    assert load["mode"] == ("packed" if runtime == "torch" else "dense")


def test_verify_moe_run_via_export(moe_run):
    """transformers 5 fuses MoE experts on load, so the torch runtime goes through a dequantised HF export."""
    from snug.verify import verify

    res = verify(moe_run, runtime="torch", device="cpu", gen_tokens=8)
    assert res["passed"], [c for c in res["checks"] if not c["passed"]]
    assert next(c for c in res["checks"] if c["name"] == "load")["mode"] == "hf-export"


def test_estimator_rows_and_calibration(tmp_path, monkeypatch):
    from snug import calibration, hardware
    from snug.arch import get_arch, tiny_moe_config
    from snug.estimate import estimate

    monkeypatch.setenv("SNUG_HOME", str(tmp_path))
    cfg = tiny_moe_config(num_hidden_layers=4)
    arch = get_arch(cfg)

    class Ck:
        config = cfg
        dir = tmp_path

    for key in ("rtx4090", "cpu-ddr5", "m4"):
        hw = hardware.get(key)
        for rt in (["mlx"] if key == "m4" else ["fused"]) + ["torch", "torch-dense"]:
            e = estimate(arch, Ck, 2.5, hw, rt)
            lo, mid, hi = e.tok_s
            assert 0 < lo <= mid <= hi, (key, rt)
    hw = hardware.get("rtx4090")
    base = estimate(arch, Ck, 2.5, hw, "torch").tok_s[1]
    calibration.record("rtx4090", "torch", "x", True, base, base * 2, params=5e9)
    assert abs(estimate(arch, Ck, 2.5, hw, "torch").tok_s[1] / base - 2) < 1e-6
    calibration.record("rtx4090", "torch", "x", True, base, base * 9, params=1e8)    # tiny: ignored
    assert calibration.factor("rtx4090", "torch")[1] == 1


def test_hardware_name_matching():
    from snug.hardware import match_name

    assert match_name("NVIDIA GeForce RTX 4090") == "rtx4090"
    assert match_name("NVIDIA GeForce RTX 4060 Ti") == "rtx4060ti"
    assert match_name("AMD Radeon RX 7900 XTX") == "rx7900xtx"
    assert match_name("NVIDIA H100 80GB HBM3") == "h100"
    assert match_name("Some Unknown GPU") is None


def test_agent_tools_policy(tmp_path):
    from snug.agent.tools import REPO, Policy, Tools

    t = Tools(Policy(approval="auto", work_dir=tmp_path), log=lambda m: None)
    txt, err = t.call("write_file", {"path": "snug/arch.py", "content": "x"})
    assert err and "refused" in txt                       # core is read-only by default
    txt, err = t.call("write_file", {"path": "/etc/passwd", "content": "x"})
    assert err
    txt, err = t.call("run", {"command": "curl http://example.com"})
    assert err and "blocked" in txt
    txt, err = t.call("run", {"command": "echo hi"})
    assert err and "auto-approve" in txt                  # not allow-listed under auto
    txt, err = t.call("run", {"command": "python -m snug runtimes --json"})
    assert not err and "torch" in txt
    txt, err = t.call("read_file", {"path": "snug/runtimes.py", "limit": 3})
    assert not err and "1\t" in txt
    txt, err = t.call("write_file", {"path": "tests/agent/_tmp_probe.txt", "content": "ok"})
    assert not err
    (REPO / "tests" / "agent" / "_tmp_probe.txt").unlink()
    txt, err = t.call("write_file", {"path": "x"})        # missing field
    assert err and "INVALID_INPUT" in txt


def test_agent_loop_with_scripted_provider(tmp_path, monkeypatch):
    """The loop runs tools, feeds results back and stops on finish (no network, no API key)."""
    from types import SimpleNamespace

    import snug.agent.loop as L
    from snug.agent.providers import Call, Turn

    script = [
        Turn("looking", [Call("c1", "run", {"command": "python -m snug host --json"})], "tool_use"),
        Turn("", [Call("c2", "read_file", {"path": "README.md", "limit": 2}),
                  Call("c3", "write_file", None, "INVALID_JSON: {")], "tool_use"),
        Turn("done", [Call("c4", "finish", {"status": "success", "summary": "all good"})], "tool_use"),
    ]
    seen = []

    class Fake:
        name = "fake"

        def start(self, system, tools, user):
            assert "runtime engineer" in system and any(t["name"] == "verify" for t in tools)

        def next(self):
            return script.pop(0)

        def add_results(self, results):
            seen.append(results)

        def nudge(self, text):
            pass

    monkeypatch.setattr(L, "make", lambda *a, **k: Fake())
    monkeypatch.setattr(L, "REPO", tmp_path)
    a = SimpleNamespace(target="runtime", model=None, run="runs/x", runtime=None, goal=None, approval="auto",
                        allow_core=False, provider="fake", agent_model=None, base_url=None, effort="high", max_turns=10)
    em = Quiet()
    assert L.run_agent(a, em) == 0
    assert not seen[0][0][2]                             # host ran fine
    assert seen[1][1][2] and "INVALID_JSON" in seen[1][1][1]
    done = next(e for e in em.events if e["type"] == "agent_done")
    assert done["status"] == "success" and Path(done["report"]).read_text().count("all good") == 1


def test_openai_compatible_providers(tmp_path, monkeypatch):
    """chatgpt / kimi / local presets against a fake server: model auto-pick, 400 adaptation, reasoning replay,
    and a full agent run over HTTP."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from types import SimpleNamespace

    import snug.agent.loop as L
    from snug.agent import providers as P

    seen = []
    script = [
        {"reasoning_content": "think", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "run", "arguments": '{"command": "python -m snug host --json"}'}}]},
        {"content": "done", "tool_calls": [
            {"id": "b", "type": "function", "function": {"name": "finish", "arguments": '{"status": "success", "summary": "ok via http"}'}}]},
    ]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, {"data": [{"id": "qwen3-coder-local"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if "temperature" in body:
                return self._send(400, {"error": {"message": "temperature is not supported for this model"}})
            msg = dict(role="assistant", **script.pop(0))
            self._send(200, {"choices": [{"message": msg, "finish_reason": "tool_calls"}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        p = P.make("local", None, base)                      # model picked from /models
        assert p.model == "qwen3-coder-local" and p.name == "openai"
        monkeypatch.delenv("MOONSHOT_API_KEY", raising=False)
        with pytest.raises(SystemExit, match="MOONSHOT_API_KEY"):
            P.make("kimi", "kimi-k2", None)                  # hosted preset needs its key
        assert P.PRESETS["chatgpt"][3] == "max_completion_tokens"

        monkeypatch.setattr(L, "REPO", tmp_path)
        a = SimpleNamespace(target="runtime", model=None, run="runs/x", runtime=None, goal=None, approval="auto",
                            allow_core=False, provider="lmstudio", agent_model=None, base_url=base, effort="high",
                            max_turns=10, api_key_env=None)
        em = Quiet()
        assert L.run_agent(a, em) == 0
        assert "temperature" in seen[0] and "temperature" not in seen[1]       # adapted after the 400
        replay = [m for m in seen[-1]["messages"] if m["role"] == "assistant"][0]
        assert replay.get("reasoning_content") == "think"                     # thinking handed back
        assert next(e for e in em.events if e["type"] == "agent_done")["status"] == "success"
    finally:
        srv.shutdown()


def _cfg(tmp_path, **kw):
    (tmp_path / "config.json").write_text(json.dumps(kw))
    return tmp_path


def test_kapitsa_check(tmp_path, monkeypatch):
    """`snug kapitsa` on configs alone: the ported model, a known family that still needs work, an unknown one."""
    from snug import kapitsa as kp

    fn = dict(model_type="qwen4_exp_text", hidden_size=2560, moe_intermediate_size=640, num_experts=512,
              num_experts_per_tok=8)
    monkeypatch.setattr(kp, "_sizes", lambda *a: ([dict(bits=2.0, ram_gb=30.0, fits=True)], 80.0))
    c = kp.check(_cfg(tmp_path, **fn), "m1-max", 64)
    assert not c["work"] and c["verdict"].startswith("supported") and "tune" not in c["verdict"]
    assert "tune it for m4" in kp.check(tmp_path, "m4", 64)["verdict"]
    # same family, another expert width: never reported as ready
    c = kp.check(_cfg(tmp_path, **{**fn, "moe_intermediate_size": 512}), "m1-max", 64)
    assert c["work"] and not c["verdict"].startswith("supported")
    monkeypatch.setattr(kp, "_sizes", lambda *a: ([dict(bits=2.0, ram_gb=30.0, fits=False)], 80.0))
    assert "does not fit" in kp.check(_cfg(tmp_path, **fn), "m4", 16)["verdict"]
    monkeypatch.setattr(kp, "_sizes", lambda *a: ([], None))
    c = kp.check(_cfg(tmp_path, model_type="newllm", text_config=dict(model_type="newllm_text", hidden_size=4096,
                                                                     intermediate_size=12288)), "m4", 16)
    assert c["model_type"] == "newllm_text" and "new architecture" in c["verdict"]
    assert "--target arch" in c["work"][0]["what"]
    with pytest.raises(SystemExit):
        kp.check(tmp_path / "nothing", "m4", 16)


def test_kapitsa_agent_target(tmp_path):
    from snug.agent.loop import TARGETS, _task
    from snug.agent.tools import REPO, Policy, Tools

    assert "kapitsa/README.md" in _task("kapitsa", "/m", None, None, None) and "kapitsa" in TARGETS
    ok = Tools(Policy(approval="auto", work_dir=tmp_path, extra_write=[REPO / "kapitsa" / "ported.json"]), log=lambda m: None)
    assert REPO / "kapitsa" / "ported.json" in ok.policy.write_roots()
    _, err = ok.call("write_file", {"path": "kapitsa/build.sh", "content": "x"})
    assert err                                                  # the build script itself stays out of reach
