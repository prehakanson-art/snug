"""The agent's tools: read / search / write / edit files, run commands, run Snug's verify harness, finish.

Safety model
------------
* Reads are allowed anywhere inside the repository and the model folder(s) the task names.
* Writes are allowed only under: ``snug/plugins/``, ``tests/agent/``, ``runs/``, ``~/.snug/`` (and ``snug/`` itself
  with ``--allow-core``, which first backs every touched file up into the agent run folder).
* Commands: ``approval="ask"`` (default) asks the person at the terminal before anything off the allow-list;
  ``"auto"`` runs allow-listed commands and refuses the rest (the agent is told why); ``"trust"`` runs everything.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

ALLOWED_CMD_PREFIXES = (
    "python -m snug", "python -m pytest", "pytest", "snug ", "uv run snug", "uv run pytest", "uv run python -m snug",
    "nvidia-smi", "rocm-smi", "ls", "cat ", "head ", "tail ", "wc ", "git status", "git diff", "python tests/agent/",
    "python snug/plugins/", "python -c", "kapitsa/build.sh", "runs/kapitsa-src/build/lbnl_check",
    "runs/kapitsa-src/build/fn_eval",
)
DENY_PATTERNS = (r"\brm\s+-rf?\s+[/~]", r"\bsudo\b", r"\bcurl\b", r"\bwget\b", r"pip\s+install", r"uv\s+(add|pip)",
                 r">\s*/dev/sd", r"\bmkfs\b", r"\bshutdown\b", r"git\s+push", r"\bdd\s+if=")

MAX_OUT = 12000


def _clip(s: str, n: int = MAX_OUT) -> str:
    if len(s) <= n:
        return s
    half = n // 2
    return s[:half] + f"\n... [{len(s) - n} chars cut] ...\n" + s[-half:]


@dataclass
class Policy:
    approval: str = "ask"                  # ask | auto | trust
    allow_core: bool = False
    extra_read: list = field(default_factory=list)
    extra_write: list = field(default_factory=list)
    work_dir: Path = REPO / "runs" / "agent"
    ask_fn: object = None                  # callable(prompt) -> bool

    def write_roots(self) -> list[Path]:
        from ..plugins import user_dir

        roots = [REPO / "snug" / "plugins", REPO / "tests" / "agent", REPO / "runs", user_dir()]
        if self.allow_core:
            roots.append(REPO / "snug")
        roots += self.extra_write
        return [r.resolve() for r in roots]

    def read_roots(self) -> list[Path]:
        from ..plugins import user_dir

        return [REPO.resolve(), user_dir().resolve()] + [Path(p).expanduser().resolve() for p in self.extra_read]


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return (p if p.is_absolute() else REPO / p).resolve()


def _inside(p: Path, roots: list[Path]) -> bool:
    return any(p == r or r in p.parents for r in roots)


class Tools:
    def __init__(self, policy: Policy, log=print):
        self.policy = policy
        self.log = log
        self.finished: dict | None = None
        self.backups = policy.work_dir / "backup"

    # ------------------------------------------------------------------ schemas
    @staticmethod
    def schemas() -> list[dict]:
        S = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
        return [
            dict(name="read_file", description="Read a text file (line-numbered). Use offset/limit for big files.",
                 input_schema=S({"path": {"type": "string"}, "offset": {"type": "integer", "description": "first line, 1-based"},
                                 "limit": {"type": "integer", "description": "max lines (default 400)"}}, ["path"])),
            dict(name="list_files", description="List files under a folder matching a glob (default '*').",
                 input_schema=S({"path": {"type": "string"}, "pattern": {"type": "string"}}, ["path"])),
            dict(name="search", description="Regex search in files (like grep -n). Returns up to 200 matching lines.",
                 input_schema=S({"pattern": {"type": "string"}, "path": {"type": "string"},
                                 "glob": {"type": "string", "description": "file glob, default *.py"}}, ["pattern"])),
            dict(name="write_file", description="Create or overwrite a text file with the full contents. Only under "
                 "snug/plugins/, tests/agent/, runs/, ~/.snug/ (and snug/ when core edits are allowed).",
                 input_schema=S({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"])),
            dict(name="edit_file", description="Replace one exact, unique occurrence of old_text with new_text.",
                 input_schema=S({"path": {"type": "string"}, "old_text": {"type": "string"},
                                 "new_text": {"type": "string"}}, ["path", "old_text", "new_text"])),
            dict(name="run", description="Run a shell command from the repository root and return exit code + output. "
                 "`python` is Snug's interpreter. Prefer `python -m snug <cmd> --json`. Default timeout 900 s.",
                 input_schema=S({"command": {"type": "string"}, "timeout_s": {"type": "integer"}}, ["command"])),
            dict(name="verify", description="Run `snug verify` on a packed run with a runtime and return the checks "
                 "(decode, affine, load, logits vs reference, cache, generate, speed) as JSON.",
                 input_schema=S({"run": {"type": "string"}, "runtime": {"type": "string"},
                                 "device": {"type": "string"}, "reference": {"type": "boolean"}}, ["run"])),
            dict(name="finish", description="End the task with a report for the person.",
                 input_schema=S({"status": {"type": "string", "enum": ["success", "partial", "failed"]},
                                 "summary": {"type": "string", "description": "markdown report: files written, "
                                             "verify results, measured vs estimated tok/s, open issues"}},
                                ["status", "summary"])),
        ]

    # ------------------------------------------------------------------ validation
    def validate(self, name: str, args) -> str | None:
        schema = next((s["input_schema"] for s in self.schemas() if s["name"] == name), None)
        if schema is None:
            return f"unknown tool {name!r}"
        if not isinstance(args, dict):
            return "tool input must be a JSON object"
        for k in schema["required"]:
            if k not in args:
                return f"missing required field {k!r}"
        types = {"string": str, "integer": int, "boolean": bool}
        for k, v in args.items():
            if k not in schema["properties"]:
                return f"unexpected field {k!r}"
            t = types.get(schema["properties"][k].get("type"))
            if t and not isinstance(v, t):
                return f"field {k!r} must be {schema['properties'][k]['type']}"
        return None

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict) -> tuple[str, bool]:
        """-> (result text, is_error)."""
        err = self.validate(name, args)
        if err:
            return f"INVALID_INPUT: {err}", True
        try:
            return getattr(self, "t_" + name)(**args)
        except Exception as e:  # tool bugs must not kill the run
            return f"{type(e).__name__}: {e}", True

    def t_read_file(self, path, offset=1, limit=400):
        p = _resolve(path)
        if not _inside(p, self.policy.read_roots()):
            return f"read refused: {p} is outside the repository / allowed folders", True
        lines = p.read_text(errors="replace").splitlines()
        sel = lines[max(0, offset - 1) : max(0, offset - 1) + limit]
        body = "\n".join(f"{i + offset:>6}\t{l}" for i, l in enumerate(sel))
        more = f"\n[{len(lines)} lines total]" if len(lines) > offset - 1 + limit else ""
        return _clip(body + more), False

    def t_list_files(self, path, pattern="*"):
        p = _resolve(path)
        if not _inside(p, self.policy.read_roots()):
            return f"refused: {p} is outside the allowed folders", True
        items = sorted(str(x.relative_to(p)) + ("/" if x.is_dir() else "") for x in p.glob(pattern))
        items = [i for i in items if "__pycache__" not in i and ".venv" not in i][:400]
        return "\n".join(items) or "(nothing)", False

    def t_search(self, pattern, path=".", glob="*.py"):
        p = _resolve(path)
        if not _inside(p, self.policy.read_roots()):
            return f"refused: {p} is outside the allowed folders", True
        rx = re.compile(pattern)
        out = []
        files = [p] if p.is_file() else [f for f in p.rglob(glob) if ".venv" not in f.parts and "runs" not in f.parts]
        for f in files:
            try:
                for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                    if rx.search(line):
                        out.append(f"{f.relative_to(REPO) if REPO in f.parents else f}:{i}: {line.strip()[:200]}")
                        if len(out) >= 200:
                            return "\n".join(out) + "\n[truncated at 200]", False
            except (OSError, UnicodeDecodeError):
                continue
        return "\n".join(out) or "(no matches)", False

    def _check_write(self, p: Path) -> str | None:
        if not _inside(p, self.policy.write_roots()):
            return (f"write refused: {p} is outside the writable folders "
                    f"({', '.join(str(r) for r in self.policy.write_roots())})")
        if self.policy.allow_core and (REPO / "snug") in p.parents and p.exists():
            dst = self.backups / p.relative_to(REPO)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, dst)
        return None

    def t_write_file(self, path, content):
        p = _resolve(path)
        err = self._check_write(p)
        if err:
            return err, True
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        self.log(f"  wrote {p.relative_to(REPO) if REPO in p.parents else p} ({len(content)} chars)")
        return f"wrote {p} ({len(content.splitlines())} lines)", False

    def t_edit_file(self, path, old_text, new_text):
        p = _resolve(path)
        err = self._check_write(p)
        if err:
            return err, True
        s = p.read_text()
        n = s.count(old_text)
        if n != 1:
            return f"old_text occurs {n} times in {p} (must be exactly once; include more context)", True
        p.write_text(s.replace(old_text, new_text))
        self.log(f"  edited {p.relative_to(REPO) if REPO in p.parents else p}")
        return f"edited {p}", False

    def _approve(self, command: str) -> tuple[bool, str]:
        for pat in DENY_PATTERNS:
            if re.search(pat, command):
                return False, f"command matches a blocked pattern ({pat}); find another way or report it"
        mode = self.policy.approval
        if mode == "trust":
            return True, ""
        listed = command.strip().startswith(ALLOWED_CMD_PREFIXES)
        if listed and mode in ("auto", "ask"):
            return True, ""
        if mode == "auto":
            return False, "not on the auto-approve list (python -m snug / pytest / ls / cat ...); use those or report"
        ok = bool(self.policy.ask_fn and self.policy.ask_fn(f"Run this command?\n    {command}\n[y/N] "))
        return ok, "" if ok else "the person declined this command"

    def t_run(self, command, timeout_s=900):
        ok, why = self._approve(command)
        if not ok:
            return f"command not run: {why}", True
        cmd = command
        # `python` / `snug` -> this interpreter, so the agent always uses Snug's environment
        cmd = re.sub(r"^(uv run )?python3?\b", shlex.quote(sys.executable), cmd.strip())
        cmd = re.sub(r"^(uv run )?snug\b", shlex.quote(sys.executable) + " -m snug", cmd)
        self.log(f"  $ {command}")
        t0 = time.time()
        env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
        try:
            r = subprocess.run(cmd, shell=True, cwd=REPO, capture_output=True, text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return _clip(f"TIMEOUT after {timeout_s}s\n{out}"), True
        out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr.strip() else "")
        return _clip(f"exit {r.returncode} ({time.time() - t0:.0f}s)\n{out}"), r.returncode != 0

    def t_verify(self, run, runtime="auto", device="auto", reference=True):
        cmd = [sys.executable, "-m", "snug", "verify", "--run", run, "--runtime", runtime, "--device", device, "--json"]
        if not reference:
            cmd.append("--no-reference")
        self.log(f"  verify {run} ({runtime})")
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=3600)
        res = None
        for line in r.stdout.splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "verify_result":
                res = ev
            elif ev.get("type") == "error":
                res = res or ev
        if res is None:
            return _clip(f"verify crashed (exit {r.returncode})\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}"), True
        return _clip(json.dumps(res, indent=1)), not res.get("passed", False)

    def t_finish(self, status, summary):
        self.finished = dict(status=status, summary=summary)
        return "ok", False
