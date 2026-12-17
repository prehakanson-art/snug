"""The agent run: task prompt -> tool loop -> report (runs/agent/<id>/report.md + transcript.jsonl)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .. import host
from .providers import make
from .tools import REPO, Policy, Tools

TARGETS = {
    "runtime": (
        "Make this model runnable with Snug on this machine. Find or create a packed run of it (if there is no "
        "run, use the tiny-copy workflow; do not start a full-size compression), make `snug verify` pass with a "
        "runtime that handles it (built-in if it works; otherwise write a runtime plugin, and an arch plugin if "
        "compression support is missing), then measure speed and compare it with `snug estimate`."),
    "arch": (
        "Add compression support for this model's architecture: write an arch plugin whose tensor names match the "
        "checkpoint and whose torch forward matches transformers (`snug arch-check` on a tiny copy must pass), "
        "compress the tiny copy, and make `snug verify` pass on it."),
    "fused": (
        "Build a fast runtime plugin for this machine's accelerator: a fused trellis-decode matvec for batch-1 "
        "decode (Triton on NVIDIA/AMD, a C++ extension on CPU), bit-compatible with snug/trellis_torch.py. Test the "
        "kernel alone first, then `snug verify` with your runtime, then bench it against the built-in `torch` "
        "runtime and `snug estimate --runtime fused`. Report measured vs estimated tok/s."),
    "kapitsa": (
        "Make LittleBit-NL packs of this model run on Kapitsa, the fast C++ / Metal engine for Macs. Read "
        "kapitsa/README.md first and follow 'Porting another model'; `snug kapitsa` lists what is missing for this "
        "model. Work in runs/kapitsa-src (`kapitsa/build.sh` makes and builds it). Stop and report if the model cannot "
        "fit this Mac. Every step needs its exactness check before the next, speed work comes last, and the result must "
        "beat Snug's own runtime on the same pack. Finish with `kapitsa/build.sh --save`, an entry in "
        "kapitsa/ported.json only if all checks passed, and what you learned added to kapitsa/README.md."),
    "fix": (
        "A runtime fails `snug verify` on the given run. Reproduce the failure, find the cause, fix it (in plugin "
        "code; core only if allowed), and show `snug verify` passing."),
}


def _task(target: str, model: str | None, run: str | None, runtime: str | None, goal: str | None) -> str:
    h = host.info()
    gpus = ", ".join(f"{g['name']} ({g['vram_gb']:.0f} GB)" if g["vram_gb"] else g["name"] for g in h.gpus) or "none"
    lines = [f"Task ({target}): {TARGETS[target]}"]
    if goal:
        lines.append(f"Extra instructions from the person: {goal}")
    if model:
        lines.append(f"Model checkpoint folder: {model}")
    if run:
        lines.append(f"Packed run: {run}")
    if runtime:
        lines.append(f"Runtime: {runtime}")
    lines.append(f"This machine: {h.os} {h.arch}, Python {h.python}, CPU {h.cpu}, {h.ram_gb} GB RAM, GPUs: {gpus}, "
                 f"MLX available: {h.mlx}, best torch device: {h.torch_device}.")
    lines.append("Start by looking (host, support, config), make a short plan, then work. Finish with the finish tool.")
    return "\n".join(lines)


def run_agent(a, em) -> int:
    knowledge = (Path(__file__).parent / "knowledge.md").read_text()
    rid = time.strftime("%Y%m%d-%H%M%S")
    wd = REPO / "runs" / "agent" / rid
    wd.mkdir(parents=True, exist_ok=True)
    tr_path = wd / "transcript.jsonl"

    def log(msg):
        if em.json_mode:
            em.emit("agent_log", message=msg)
        else:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()

    def ask(prompt):
        if not sys.stdin.isatty():
            return False
        sys.stderr.write(prompt)
        sys.stderr.flush()
        return sys.stdin.readline().strip().lower() in ("y", "yes")

    extra = [p for p in (a.model,) if p]
    policy = Policy(approval=a.approval, allow_core=a.allow_core, extra_read=extra, work_dir=wd, ask_fn=ask)
    if a.target == "kapitsa":
        policy.extra_write = [REPO / "kapitsa" / f for f in ("ported.json", "README.md")]
    tools = Tools(policy, log=log)
    prov = make(a.provider, a.agent_model, a.base_url, effort=a.effort,
                api_key_env=getattr(a, "api_key_env", None))
    task = _task(a.target, a.model, a.run, a.runtime, a.goal)
    prov.start(knowledge, tools.schemas(), task)
    log(f"snug agent {rid}: {a.target} with {prov.name}:{getattr(prov, 'model', '')} (approval: {a.approval})")
    usage_tot: dict = {}

    def record(kind, **kw):
        with tr_path.open("a") as f:
            f.write(json.dumps(dict(kind=kind, t=time.time(), **kw), default=str) + "\n")

    record("task", text=task)
    for turn_i in range(a.max_turns):
        turn = prov.next()
        for k, v in turn.usage.items():
            usage_tot[k] = usage_tot.get(k, 0) + v
        record("assistant", text=turn.text, calls=[c.__dict__ for c in turn.calls], stop=turn.stop, usage=turn.usage)
        if turn.text.strip():
            log("\n" + turn.text.strip() + "\n")
        if turn.stop == "refusal":
            log("the model declined to continue (refusal); stopping")
            break
        if not turn.calls:
            if tools.finished:
                break
            prov.nudge("Continue with the task using the tools, or call finish with your report.")
            continue
        results = []
        for c in turn.calls:
            if c.invalid or c.input is None:
                results.append((c.id, c.invalid or "INVALID_JSON", True))
                continue
            txt, err = tools.call(c.name, c.input)
            results.append((c.id, txt, err))
            record("tool", name=c.name, input=c.input if c.name not in ("write_file",) else
                   {k: (v if k != "content" else f"<{len(v)} chars>") for k, v in c.input.items()},
                   error=err, result=txt[:4000])
        prov.add_results(results)
        if tools.finished:
            break
    else:
        log(f"stopped after {a.max_turns} turns without finishing")

    fin = tools.finished or dict(status="partial", summary="(the agent stopped without a report; see transcript)")
    report = f"# snug agent {rid} — {a.target}: {fin['status']}\n\n{fin['summary']}\n\n---\nusage: {usage_tot}\n"
    (wd / "report.md").write_text(report)
    em.emit("agent_done", id=rid, status=fin["status"], report=str(wd / "report.md"), usage=usage_tot)
    if not em.json_mode:
        print("\n" + report)
        print(f"report: {wd / 'report.md'}\ntranscript: {tr_path}")
    return 0 if fin["status"] == "success" else 2
