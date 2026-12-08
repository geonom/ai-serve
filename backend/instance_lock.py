"""One ai-serve per user on a machine (owner 2026-12-08): a second installation (the Mac app beside a checkout) mixed
up ports, plugins and memory. The running gateway holds an flock on a file in the user's home and writes there which
folder and port it serves. Another installation's gateway is refused with a plain message -- unless AI_SERVE_MULTI=1
(development: both run, each on its own port; plugin ports are checked per installation, registry.owner).
The lock goes with the process (flock): a crashed gateway leaves no stale lock, only a stale file, which counts as free.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import fcntl
except ImportError:          # Windows: no flock -- no lock there (it was never refused before either)
    fcntl = None

LOCK = Path(os.environ.get("AI_SERVE_INSTANCE_LOCK") or Path.home() / ".ai-serve-running")


def multi_allowed() -> bool:
    return os.environ.get("AI_SERVE_MULTI", "").strip() not in ("", "0", "false", "no")


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _held(path: Path) -> bool:
    """Someone holds the lock right now (a separate open file description: works inside one process too)."""
    if fcntl is None:
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def running_other(path: Path = LOCK, home: str = "") -> Optional[Dict[str, Any]]:
    """The ai-serve running for this user from another folder: {home, port, pid}, or None."""
    if not _held(path):
        return None
    info = _read(path) or {}
    if os.path.realpath(str(info.get("home") or "")) == os.path.realpath(home or "/nonexistent"):
        return None
    return info


@dataclass
class Held:
    ok: bool
    other: Optional[Dict[str, Any]] = None
    fd: Optional[int] = None

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def acquire(path: Path = LOCK, home: str = "", port: int = 0) -> Held:
    """Take the lock for this gateway. Refused (ok False) when another installation holds it -- with AI_SERVE_MULTI
    set, allowed anyway (ok True, other filled, nothing written: the first one stays the one named)."""
    if fcntl is None:
        return Held(ok=True)
    other = running_other(path, home)
    if other is not None:
        return Held(ok=multi_allowed(), other=other)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:          # the same folder's other gateway holds it (a restart racing): not ours to refuse
        os.close(fd)
        return Held(ok=True, other=_read(path))
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps({"home": os.path.realpath(home), "port": port, "pid": os.getpid()}).encode())
    return Held(ok=True, other=None, fd=fd)


def refusal(other: Dict[str, Any]) -> str:
    return (f"Another ai-serve runs on this machine (folder {other.get('home')}, port {other.get('port')}). "
            f"Stop it first -- in its folder: ./ai-serve stop --all -- or set AI_SERVE_MULTI=1 to run both "
            f"(for development).")
