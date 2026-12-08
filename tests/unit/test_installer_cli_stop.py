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
