"""`./ai-serve notify` (installer/notifier.py): notices as desktop notifications on Linux, against a stand-in gateway."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from installer import notifier as NT

BOARD = {"started": 1.0, "notices": []}


class FakeGateway(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/api/notices"
        body = json.dumps(BOARD).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def gateway():
    BOARD.update(started=1.0, notices=[])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_port
    srv.shutdown()


def n(i, notify=True, text=None, allowed=True):
    return {"id": i, "source": "mail", "source_name": "Mail", "kind": "needs_you", "text": text or f"thing {i}",
            "notify": notify, "allowed": allowed}


def test_nothing_on_the_first_look_then_each_new_one_once():
    s = NT.Shown()
    assert s.fresh(1.0, [n(1)]) == []                      # waited before: in the dashboard, no pop-up
    assert s.fresh(1.0, [n(1), n(2), n(3, notify=False)]) == [n(2)]
    assert s.fresh(1.0, [n(1), n(2)]) == []
    assert s.fresh(2.0, [n(1)]) == [n(1)]                  # a restarted gateway counts from 1 again


def test_it_shows_new_notices_and_collapses_a_burst(gateway):
    shown = []
    stop = threading.Event()
    t = threading.Thread(target=NT.run, args=(gateway,), kwargs={
        "show_fn": lambda title, text, click: shown.append((title, text)), "stop": stop, "poll_s": 0.05}, daemon=True)
    BOARD["notices"] = [n(1)]
    t.start()
    time.sleep(0.3)
    BOARD["notices"] = [n(1), n(2, text="A mail waits for your yes")]
    time.sleep(0.3)
    BOARD["notices"] = [n(1), n(2), n(3), n(4), n(5)]
    time.sleep(0.3)
    stop.set()
    t.join(2)
    assert shown == [("Mail", "A mail waits for your yes"), ("ai-serve", "3 new notices -- open ai-serve to see them")]


def test_once_prints_what_the_settings_let_show(gateway, capsys):
    BOARD["notices"] = [n(1, text="shown"), n(2, text="muted", allowed=False)]
    assert NT.once(gateway) == 0
    out = capsys.readouterr().out
    assert "Mail: shown" in out and "muted" not in out
    assert NT.once(1) == 1                                 # nobody there


def test_the_text_goes_as_an_argument(monkeypatch):
    monkeypatch.setattr(NT.shutil, "which", lambda name: "/usr/bin/" + name if name == "notify-send" else None)
    cmd = NT.show_command("Mail", "$(rm -rf ~); `x`")
    assert cmd[-3:] == ["--", "Mail", "$(rm -rf ~); `x`"] and "--action=default=Open ai-serve" in cmd
    assert "--action=default=Open ai-serve" not in NT.show_command("a", "b", with_action=False)
    monkeypatch.setattr(NT.shutil, "which", lambda name: "/usr/bin/gdbus" if name == "gdbus" else None)
    cmd = NT.show_command("Mail", 'say "hi" [1] \\ -1')
    assert cmd[:3] == ["gdbus", "call", "--session"]
    assert '"say \\"hi\\" [1] \\\\ -1"' in cmd and not any(a.startswith("-1") for a in cmd)
    monkeypatch.setattr(NT.shutil, "which", lambda name: None)
    assert NT.show_command("Mail", "t") is None


def test_autostart_entry_in_a_folder_with_spaces(tmp_path, monkeypatch):
    monkeypatch.setattr(NT, "AUTOSTART", tmp_path / "autostart" / "ai-serve-notify.desktop")
    home = tmp_path / "Application Support" / 'ai "serve"'
    NT.autostart(home, True)
    text = NT.AUTOSTART.read_text()
    assert f'Exec="{tmp_path}/Application Support/ai \\"serve\\"/ai-serve" notify' in text
    assert "removed" in NT.autostart(home, False) and not NT.AUTOSTART.exists()
    assert "wasn't" in NT.autostart(home, False)


def test_one_notifier_per_folder(tmp_path):
    fd = NT.only_one(tmp_path)
    assert fd is not None and NT.only_one(tmp_path) is None
