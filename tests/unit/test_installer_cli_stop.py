"""./ai-serve stop --all (owner's Mac test 2026-12-08: "ai-serve beenden" left Whisper and Iris running, and with the
gateway already paused, stop --all said "isn't running" and stopped nothing -- the gateway is what knows its apps)."""
from installer import cli


def test_stop_all_with_the_gateway_paused_starts_it_briefly_to_stop_its_apps(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "HERE", tmp_path)
    state = {"up": False, "started": 0, "stopped": [], "unloaded": 0}

    def start(background=False, open_page=False):
        state["started"] += 1
        state["up"] = True
        return 0
    monkeypatch.setattr(cli, "running", lambda: state["up"])
    monkeypatch.setattr(cli, "start", start)

    def call(path, method="GET", timeout=10):
        if path == "/api/services":
            return {"services": [{"id": "stt", "name": "Whisper", "instances": [{"pid": 7}]}]}
        if path == "/api/models/unload_all":
            state["unloaded"] += 1
            return {"message": "unloaded"}
    monkeypatch.setattr(cli, "call", call)

    class Resp:
        def close(self):
            pass
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda req, timeout=30: state["stopped"].append(req.full_url) or Resp())

    def wait_for(up, seconds):
        state["up"] = False
        return True
    monkeypatch.setattr(cli, "wait_for", wait_for)
    assert cli.stop(True) == 0
    assert state["started"] == 1 and state["stopped"] and state["unloaded"] == 1
    assert "briefly" in capsys.readouterr().out


def test_stop_without_all_and_the_gateway_paused_does_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "HERE", tmp_path)
    monkeypatch.setattr(cli, "running", lambda: False)
    monkeypatch.setattr(cli, "start", lambda **kw: (_ for _ in ()).throw(AssertionError("must not start")))
    assert cli.stop(False) == 0 and "isn't running" in capsys.readouterr().out


# --- ./ai-serve start with another ai-serve running (owner 2026-12-08: one per user; the second one asks) ---

def _start_env(monkeypatch, tmp_path, other):
    from backend import instance_lock
    monkeypatch.setattr(cli, "HERE", tmp_path)
    monkeypatch.setattr(cli, "running", lambda: False)
    monkeypatch.setattr(instance_lock, "running_other", lambda path=None, home="": other["now"])
    started, stopped = [], []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: started.append(a))

    def run(cmd, **kw):
        stopped.append(cmd)
        other["now"] = None
        return cli.subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli, "wait_for", lambda up, s: True)
    monkeypatch.setattr(cli, "refresh_outdated", lambda: None)
    return started, stopped


def test_start_with_another_installation_running_says_so_and_starts_nothing(monkeypatch, tmp_path, capsys):
    other = {"now": {"home": "/other/ai-serve", "port": 8031, "pid": 5}}
    started, stopped = _start_env(monkeypatch, tmp_path, other)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    assert cli.start(background=True) == 3
    assert not started and not stopped and "/other/ai-serve" in capsys.readouterr().err


def test_start_replacing_the_other_stops_it_first(monkeypatch, tmp_path):
    other = {"now": {"home": "/other/ai-serve", "port": 8031, "pid": 5}}
    started, stopped = _start_env(monkeypatch, tmp_path, other)
    assert cli.start(background=True, replace_other=True) == 0
    assert stopped and stopped[0][1:] == ["/other/ai-serve/ai-serve", "stop", "--all"] and started


def test_start_with_the_development_switch_runs_beside_the_other(monkeypatch, tmp_path):
    other = {"now": {"home": "/other/ai-serve", "port": 8031, "pid": 5}}
    started, stopped = _start_env(monkeypatch, tmp_path, other)
    monkeypatch.setenv("AI_SERVE_MULTI", "1")
    assert cli.start(background=True) == 0 and started and not stopped
