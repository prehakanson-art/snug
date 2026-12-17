"""Run directory management: run.json (immutable config), state.json (resumable progress), PAUSE."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("SNUG_RUNS") or os.environ.get("LBMAC_RUNS") or (REPO / "runs"))


def new_run_id(model_dir: str) -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + Path(model_dir).name


def run_dir(run_id_or_path: str) -> Path:
    p = Path(run_id_or_path)
    if p.exists() and (p / "run.json").exists():
        return p
    q = RUNS / Path(run_id_or_path).name
    return q


def _atomic_write(path: Path, obj: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def write_run_json(rd: Path, obj: dict):
    p = rd / "run.json"
    if p.exists():
        return
    _atomic_write(p, obj)


def read_state(rd: Path) -> dict | None:
    return read_json(rd / "state.json")


def write_state(rd: Path, state: dict):
    state["updated"] = time.time()
    _atomic_write(rd / "state.json", state)


def pause_requested(rd: Path) -> bool:
    return (rd / "PAUSE").exists()


def clear_pause(rd: Path):
    try:
        (rd / "PAUSE").unlink()
    except FileNotFoundError:
        pass


def request_pause(rd: Path):
    (rd / "PAUSE").write_text(str(time.time()))


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def list_runs() -> list[dict]:
    out = []
    if not RUNS.exists():
        return out
    for rd in sorted(RUNS.iterdir()):
        if not rd.is_dir() or rd.name.startswith("."):
            continue
        rj = read_json(rd / "run.json")
        if rj is None:
            continue
        st = read_state(rd) or {}
        status = st.get("status", "failed")
        if status == "running" and not _pid_alive(st.get("pid")):
            status = "failed"
        out.append(dict(
            run_id=rj.get("run_id", rd.name), model=rj.get("model"), variant=rj.get("variant"), status=status,
            layer=st.get("layers_done", 0), num_layers=rj.get("num_layers"), created=rj.get("created"),
        ))
    return out
