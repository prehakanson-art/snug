"""Plugin discovery for architectures (compression) and runtimes (inference).

Plugins are plain Python files, so the runtime agent (``snug agent``) -- or a person -- can add support for a new
model without touching Snug's core. Search path, in order (later wins on a name clash):

1. ``snug/plugins/archs/*.py`` and ``snug/plugins/runtimes/*.py``   (shipped / agent-written, in this repo)
2. ``~/.snug/archs/*.py`` and ``~/.snug/runtimes/*.py``             (per user)
3. every folder in ``$SNUG_PLUGIN_PATH`` (os.pathsep-separated), with ``archs/`` / ``runtimes/`` subfolders

An **arch plugin** defines ``ARCHS = {"model_type": ArchSubclass}`` (subclass of ``snug.arch.Arch``).
A **runtime plugin** defines ``RUNTIME = {...}`` and ``load(...)``; see ``snug/runtimes.py`` for the contract.
Files starting with ``_`` are skipped. A plugin that fails to import is reported, never fatal.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_cache: dict[str, list] = {}
errors: dict[str, str] = {}


def user_dir() -> Path:
    return Path(os.environ.get("SNUG_HOME", Path.home() / ".snug"))


def search_dirs(kind: str) -> list[Path]:
    dirs = [_HERE / kind, user_dir() / kind]
    for p in filter(None, os.environ.get("SNUG_PLUGIN_PATH", "").split(os.pathsep)):
        dirs.append(Path(p) / kind)
    return dirs


def load_modules(kind: str, refresh: bool = False) -> list:
    """Import every plugin file of ``kind`` ("archs" | "runtimes"); returns the modules."""
    if kind in _cache and not refresh:
        return _cache[kind]
    mods = []
    for d in search_dirs(kind):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.py")):
            if f.name.startswith("_"):
                continue
            name = f"snug_plugin_{kind}_{f.stem}_{abs(hash(str(f))) % 10**8}"
            try:
                spec = importlib.util.spec_from_file_location(name, f)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
                mod.__snug_path__ = str(f)
                mods.append(mod)
                errors.pop(str(f), None)
            except Exception as e:  # a broken plugin must not break snug
                errors[str(f)] = f"{type(e).__name__}: {e}"
    _cache[kind] = mods
    return mods
