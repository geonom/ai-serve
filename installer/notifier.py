"""ai-serve's notices as desktop notifications on Linux -- what the menu bar icon does on a Mac
(packaging/macos/StatusItem.swift): reads GET /api/notices every 5 s and shows each notice the gateway marks `notify`
once; a click opens the dashboard. The gateway decides what may pop up (the owner's settings, at most one per plugin
and minute, 3 in 10 minutes and 10 an hour for all together; backend/notice_rules.py). Here: what waited before this
started doesn't pop up, and several new ones at once become one notification (notice_rules.collapse).

  ./ai-serve notify                      runs until stopped (Ctrl-C)
  ./ai-serve notify --once               prints what waits now and ends
  ./ai-serve notify --autostart on|off   starts it with the desktop session (~/.config/autostart, no root)

Shown with `notify-send` (libnotify) when it is there, else through D-Bus with `gdbus` (both ship with common
desktops); without either, notices are printed. Stdlib only. Tests: tests/unit/test_notifier.py."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.notice_rules import collapse

POLL_S = 5.0
AUTOSTART = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "autostart" / "ai-serve-notify.desktop"
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # the gateway is on this machine


class Shown:
    """Which notice ids were seen: new ones marked notify pop up -- none on the first look (what waited before this
    started stays in the dashboard), and a new board (the gateway restarted, ids from 1 again) is not a first look."""

    def __init__(self) -> None:
        self.board: Optional[float] = None
        self.ids: set = set()

    def fresh(self, board: float, notices: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        first = self.board is None
        if self.board != board:
            self.ids, self.board = set(), board
        out = [n for n in notices if n.get("notify") and n.get("id") not in self.ids]
        self.ids.update(n.get("id") for n in notices)
        return [] if first else out


def fetch(port: int) -> Optional[Tuple[float, List[Dict[str, Any]]]]:
    """(board start, notices), or None when the gateway doesn't answer."""
    try:
        with _LOCAL.open(f"http://127.0.0.1:{port}/api/notices", timeout=5) as r:
            d = json.loads(r.read())
    except (OSError, ValueError):
        return None
    rows = d.get("notices") if isinstance(d, dict) else None
    return (float(d.get("started") or 0), rows) if isinstance(rows, list) else None


def show_command(title: str, text: str, with_action: bool = True) -> Optional[List[str]]:
    """The command that shows one notification, or None when this desktop has no way. Text goes as an argument,
    never through a shell."""
    if shutil.which("notify-send"):
        cmd = ["notify-send", "--app-name=ai-serve", "--icon=dialog-information"]
        if with_action:
            cmd += ["--action=default=Open ai-serve", "--wait"]
        return cmd + ["--", title, text]
    if shutil.which("gdbus"):
        # gdbus reads each argument as a GVariant: strings quoted (a text like "[1]" would be an array), and no
        # negative number (it would read as an option): 10000 ms. No click here (that needs a D-Bus signal watched).
        return ["gdbus", "call", "--session", "--dest", "org.freedesktop.Notifications",
                "--object-path", "/org/freedesktop/Notifications", "--method", "org.freedesktop.Notifications.Notify",
                _gv("ai-serve"), "uint32 0", _gv("dialog-information"), _gv(title), _gv(text), "@as []",
                "@a{sv} {}", "int32 10000"]
    return None


def _gv(s: str) -> str:
    """A GVariant string literal: in double quotes, with backslash and quote escaped."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"' 


def show(title: str, text: str, on_click: Callable[[], None]) -> None:
    """One notification; a click on it (where the desktop offers that) runs on_click. Doesn't wait."""
    cmd = show_command(title, text)
    if cmd is None:
        print(f"{title}: {text}", flush=True)
        return

    def run() -> None:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired):
            return
        if r.returncode != 0 and cmd[0] == "notify-send":      # an older libnotify: no --action / --wait
            subprocess.run(show_command(title, text, with_action=False) or [], capture_output=True)
        elif r.stdout.strip() == "default":
            on_click()
    threading.Thread(target=run, daemon=True).start()


def once(port: int) -> int:
    got = fetch(port)
    if got is None:
        print(f"ai-serve doesn't answer on port {port}")
        return 1
    waiting = [n for n in got[1] if n.get("allowed")]
    for n in waiting:
        print(f"{n.get('source_name') or n.get('source')}: {n.get('text')}")
    if not waiting:
        print("Nothing waits.")
    return 0


def run(port: int, show_fn: Callable[[str, str, Callable[[], None]], None] = show,
        stop: Optional[threading.Event] = None, poll_s: float = POLL_S) -> None:
    """Shows new notices until `stop` is set (forever without one)."""
    shown = Shown()
    dashboard = f"http://localhost:{port}/"
    stop = stop or threading.Event()
    while not stop.is_set():
        got = fetch(port)
        if got is not None:
            for note in collapse(shown.fresh(*got)):
                show_fn(note["title"], note["text"], lambda: webbrowser.open(dashboard))
        stop.wait(poll_s)


def only_one(home: Path) -> Optional[int]:
    """A lock in ai-serve's folder held while this runs; None when another notifier holds it."""
    fd = os.open(str(home / ".notifier.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def desktop_entry(home: Path) -> str:
    """The XDG autostart entry: `./ai-serve notify` in ai-serve's folder (Exec quoting per the desktop entry spec)."""
    script = str(home / "ai-serve")
    quoted = '"' + "".join("\\" + c if c in '"`$\\' else c for c in script) + '"'
    return ("[Desktop Entry]\nType=Application\nName=ai-serve notices\n"
            "Comment=Shows what waits for you in ai-serve\n"
            f"Exec={quoted} notify\nX-GNOME-Autostart-enabled=true\nNoDisplay=true\n")


def autostart(home: Path, on: bool) -> str:
    if on:
        AUTOSTART.parent.mkdir(parents=True, exist_ok=True)
        AUTOSTART.write_text(desktop_entry(home), encoding="utf-8")
        return f"starts with your desktop session from now on ({AUTOSTART})"
    if AUTOSTART.exists():
        AUTOSTART.unlink()        # our own small file, written by `--autostart on`
        return f"no longer starts with your desktop session (removed {AUTOSTART})"
    return "wasn't set to start with your desktop session"


def main(home: Path, port: int, once_only: bool = False, autostart_to: Optional[str] = None) -> int:
    if autostart_to is not None:
        print(f"ai-serve notices: {autostart(home, autostart_to == 'on')}")
        return 0
    if once_only:
        return once(port)
    if sys.platform == "darwin":
        print("On a Mac the menu bar icon shows the notices (the ai-serve app).")
        return 0
    if only_one(home) is None:
        print("ai-serve notices run already for this folder.")
        return 0
    if show_command("x", "x") is None:
        print("No notify-send and no gdbus here: notices are printed instead.")
    print(f"ai-serve notices: watching http://127.0.0.1:{port}/api/notices (Ctrl-C ends)", flush=True)
    try:
        run(port)
    except KeyboardInterrupt:
        pass
    return 0
