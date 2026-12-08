"""While the setup page runs, its address (with the token) lies in ai-serve's folder, readable by this user only, so
the menu bar icon can offer it again after the browser tab was closed (owner's Mac test, 2026-12-08). It goes away
when the page ends -- also when the page is stopped from outside."""
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

from installer import wizard

ROOT = Path(__file__).resolve().parents[2]


def test_the_address_is_written_for_this_user_only_and_withdrawn(tmp_path):
    f = tmp_path / ".setup-url"
    f.write_text("old")
    f.chmod(0o644)                                   # a leftover with wider rights is narrowed, not trusted
    wizard.announce("http://127.0.0.1:5/#t=abc", f)
    assert f.read_text() == "http://127.0.0.1:5/#t=abc\n"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    wizard.withdraw(f)
    assert not f.exists()
    wizard.withdraw(f)                               # nothing there: no error


def test_a_page_stopped_from_outside_takes_its_address_away(tmp_path):
    f = tmp_path / ".setup-url"
    p = subprocess.Popen([sys.executable, str(ROOT / "installer/wizard.py"), "--no-browser", "--url-file", str(f)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=tmp_path, text=True)
    try:
        for _ in range(600):              # up to 60 s: on GitHub's macOS runner the page takes longer to look at
            if f.exists() or p.poll() is not None:   # the machine (CI 2026-12-08: 10 s weren't enough)
                break
            time.sleep(0.1)
        if not f.exists():
            p.kill()
            raise AssertionError("no address file; the page said:\n" + (p.communicate()[0] or "")[-2000:])
        assert "#t=" in f.read_text()
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=20)
    finally:
        if p.poll() is None:
            p.kill()
    assert not f.exists()
