"""Notices through the real app (backend/routers/notices.py, backend/notices.py): a tool call waiting for a yes, a
plugin's own notices, the owner's settings. Rules: test_notice_rules.py."""
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import notice_rules as N
from backend import notices
from backend.main import app
from backend.plugins import install_jobs, registry, tool_rules as R, tools as hub
from backend.plugins.contracts import parse_provides
from backend.services.domain import ServiceManifest, ServiceRegistry

client = TestClient(app, client=("127.0.0.1", 50000))


def _manifest(pid, port, provides):
    return ServiceManifest(id=pid, name=pid.title(), description="d", project_dir=Path("/x"), command=("./run.sh",),
                           env={}, port=port, bind="127.0.0.1", match=("x",), identity="none", ui=False,
                           provides=parse_provides(provides))


class FakePlugins:
    def __init__(self):
        self.say = {"notices": []}
        self.asked = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append((request.url.port, request.url.path))
        if request.url.port == 8301 and request.url.path == "/notices":
            return httpx.Response(200, json=self.say)
        return httpx.Response(404)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    from backend.routers import services as svc
    f = FakePlugins()
    ms = [_manifest("brain", 8301, {"tools": {"mcp": "/mcp", "notices": "/notices"}}),
          _manifest("mail", 8302, {"tools": {"mcp": "/mcp"}})]
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry(ms, [], {}))
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(f))

    async def nobody_else(p):
        return "ours", ""
    monkeypatch.setattr(registry, "owner", nobody_else)
    monkeypatch.setattr(hub, "CONFIRMATIONS", R.Confirmations())
    monkeypatch.setattr(notices, "SETTINGS_FILE", tmp_path / "notice_settings.json")
    monkeypatch.setattr(notices, "BOARD", N.Board())
    monkeypatch.setattr(install_jobs, "JOBS", {})
    return f


def _ask_for_yes(tool="send_mail", plugin="mail"):
    import time
    return hub.CONFIRMATIONS.create({"id": tool, "plugin": plugin, "risk": "external"}, {"to": "x@y.z"},
                                    notices.person_of(None), time.time())


def test_a_waiting_tool_call_is_a_notice_without_its_arguments(fake):
    _ask_for_yes()
    r = client.get("/api/notices")
    assert r.status_code == 200, r.text
    [n] = r.json()["notices"]
    assert n["kind"] == "needs_you" and n["source"] == "mail" and n["notify"] is True
    assert "send_mail" in n["text"] and "Mail" in n["text"] and "x@y.z" not in n["text"]
    assert n["source_name"] == "Mail" and isinstance(r.json()["started"], float)


def test_a_plugins_own_notices_are_asked_for_at_its_endpoint(fake):
    fake.say = {"notices": [{"key": "save-1", "kind": "needs_you", "text": "A note waits to be saved"},
                            {"key": "bad", "kind": "advert", "text": "x"}]}
    [n] = client.get("/api/notices").json()["notices"]
    assert (n["source"], n["key"], n["text"]) == ("brain", "save-1", "A note waits to be saved")
    assert (8301, "/notices") in fake.asked and not any(port == 8302 for port, _ in fake.asked)


def test_a_plugin_that_doesnt_run_gives_none(fake, monkeypatch):
    def down(request):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(down))
    assert client.get("/api/notices").json()["notices"] == []


def test_settings_decide_what_pops_up(fake):
    r = client.get("/api/notices/settings").json()
    assert r["enabled"] is True and r["kinds"] == list(N.KINDS) and r["muted"] == []
    assert {s["id"] for s in r["sources"]} == {"ai-serve", "brain", "mail"}
    r = client.put("/api/notices/settings", json={"enabled": True, "kinds": ["needs_you"], "muted": ["mail"]})
    assert r.status_code == 200, r.text
    _ask_for_yes()
    [n] = client.get("/api/notices").json()["notices"]
    assert n["notify"] is False and n["allowed"] is False                  # listed, but it doesn't pop up
    assert client.put("/api/notices/settings", json={"kinds": ["advert"]}).status_code == 400
    assert client.get("/api/notices/settings").json()["muted"] == ["mail"]


def test_only_the_owner_at_home_changes_them(fake, monkeypatch):
    from backend.plugins import install
    monkeypatch.setattr(install, "DELEGATED_HEADERS", ["x-acting-for"])
    r = client.put("/api/notices/settings", json={"enabled": False}, headers={"X-Acting-For": "anna"})
    assert r.status_code == 403
    assert client.get("/api/notices/settings").json()["enabled"] is True
