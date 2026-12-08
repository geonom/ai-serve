"""Which version is this, for people (owner 2026-12-08: no version of ai-serve or of a plugin could be seen in the
dashboard). ai-serve's release: what the Mac app says (AI_SERVE_RELEASE), else a RELEASE file the disk image build
writes from its tag, else `git describe` of a checkout. A plugin: the state of its repository -- its tag if HEAD has
one, else commit and date. Read from git (cached by the folder's HEAD); nothing here is trusted for anything but
showing."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_SHOWN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+() -]{0,60}$")
_cache: Dict[Tuple[str, float], Optional[Dict[str, Any]]] = {}


def _git(folder: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=5)
    return r.stdout.strip() if r.returncode == 0 else ""


def release(root: Path) -> str:
    root = Path(root)
    env = os.environ.get("AI_SERVE_RELEASE", "").strip()
    if env and _SHOWN.match(env):
        return env
    try:
        text = (root / "RELEASE").read_text(encoding="utf-8").strip()
        if text and _SHOWN.match(text):
            return text
    except OSError:
        pass
    if (root / ".git").exists():
        described = _git(root, "describe", "--tags", "--always")
        return described if _SHOWN.match(described or "") else ""
    return ""


def folder_version(folder: Path) -> Optional[Dict[str, Any]]:
    """{"tag", "commit", "date"} of a plugin folder's repository, or None when it isn't one."""
    folder = Path(folder)
    head = folder / ".git" / "HEAD"
    try:
        key = (str(folder), head.stat().st_mtime, (folder / ".git").stat().st_mtime)
    except OSError:
        return None
    if key in _cache:
        return _cache[key]
    line = _git(folder, "log", "-1", "--format=%h %cs")
    if not line:
        return None
    commit, _, date = line.partition(" ")
    tag = _git(folder, "describe", "--tags", "--exact-match") or None
    out = {"tag": tag if tag and _SHOWN.match(tag) else None, "commit": commit, "date": date}
    _cache[key] = out
    return out
