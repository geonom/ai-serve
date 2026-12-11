"""Plugin settings (backend/plugins/settings.py): one format for every plugin, shown in the dashboard (owner
2026-12-11: "Solche Einstellungen wären generell für alle Plugins wichtig"). A plugin names its settings address in
its status answer; the gateway reads the fields from there, shows them, checks the owner's changes and passes them on.
Security-relevant: what a plugin answers is untrusted, secrets never come back, only declared fields with well-typed
values reach the plugin."""
import pytest

from backend.plugins import settings as S

FIELDS = {"fields": [
    {"key": "allow_delete", "type": "bool", "label": "Delete notes", "labels": {"de": "Notizen löschen"},
     "help": "Each deletion asks you first.", "value": False},
    {"key": "level", "type": "choice", "label": "Level", "value": "b",
     "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B", "labels": {"de": "Be"}}]},
    {"key": "url", "type": "text", "label": "Address", "value": "https://cloud.example.org", "max_length": 200},
    {"key": "app_password", "type": "secret", "label": "App password", "value": {"set": True}},
    {"key": "limit", "type": "number", "label": "Limit", "value": 5, "min": 1, "max": 10, "integer": True},
    {"key": "folders", "type": "list", "label": "Folders", "value": ["/home/me/Documents"]},
], "note": "Changes apply at once."}


def test_the_settings_address_in_a_status_answer():
    assert S.settings_path({"settings": "/plugin/settings"}) == "/plugin/settings"
    for bad in ("plugin/settings", "http://evil.example/x", "//evil.example/x", "/a/../b", "/a b", 5, None, "/" + "a" * 200):
        assert S.settings_path({"settings": bad}) is None
    assert S.settings_path({}) is None and S.settings_path("x") is None


def test_fields_are_read_completely():
    out = S.normalize(FIELDS)
    assert [f["key"] for f in out["fields"]] == ["allow_delete", "level", "url", "app_password", "limit", "folders"]
    assert out["fields"][0]["labels"] == {"de": "Notizen löschen"} and out["note"] == "Changes apply at once."
    assert out["fields"][3]["value"] == {"set": True}


def test_a_secret_never_comes_back_even_if_the_plugin_sends_it():
    out = S.normalize({"fields": [{"key": "pw", "type": "secret", "label": "PW", "value": "hunter2"}]})
    assert out["fields"][0]["value"] == {"set": True} and "hunter2" not in str(out)


def test_broken_fields_are_dropped_not_guessed():
    out = S.normalize({"fields": [
        {"key": "Bad Key", "type": "bool", "label": "x"},
        {"key": "x", "type": "script", "label": "x"},
        {"key": "c", "type": "choice", "label": "c", "options": []},
        {"key": "ok", "type": "bool", "label": "ok", "value": "yes"},
        {"key": "ok", "type": "bool", "label": "twice"},
    ]})
    assert [(f["key"], f["value"]) for f in out["fields"]] == [("ok", False)]
    assert S.normalize("nonsense") == {"fields": [], "note": ""}


def test_long_texts_are_cut_and_many_fields_capped():
    out = S.normalize({"fields": [{"key": f"k{i}", "type": "bool", "label": "L" * 500} for i in range(80)]})
    assert len(out["fields"]) == S.MAX_FIELDS and len(out["fields"][0]["label"]) <= 120


def test_a_good_change_passes_typed():
    fields = S.normalize(FIELDS)["fields"]
    values = S.parse_update(fields, {"values": {"allow_delete": True, "level": "a", "url": "https://x.org",
                                                "app_password": "new-one", "limit": 7, "folders": ["/a", "/b"]}})
    assert values == {"allow_delete": True, "level": "a", "url": "https://x.org", "app_password": "new-one",
                      "limit": 7, "folders": ["/a", "/b"]}


def test_an_empty_secret_keeps_the_old_one():
    fields = S.normalize(FIELDS)["fields"]
    assert S.parse_update(fields, {"values": {"app_password": "", "allow_delete": False}}) == {"allow_delete": False}


@pytest.mark.parametrize("values", [
    {"unknown": 1},
    {"allow_delete": "true"},
    {"level": "c"},
    {"url": "x" * 201},
    {"url": 5},
    {"limit": 11},
    {"limit": 2.5},
    {"limit": True},
    {"folders": "/a"},
    {"folders": ["/a", 3]},
    {"folders": ["/x"] * 51},
    {"app_password": 123},
])
def test_bad_changes_are_refused_with_the_field_named(values):
    fields = S.normalize(FIELDS)["fields"]
    with pytest.raises(S.SettingsRefused) as e:
        S.parse_update(fields, {"values": values})
    assert list(values)[0] in e.value.errors


def test_the_body_must_hold_values():
    with pytest.raises(S.SettingsRefused):
        S.parse_update(S.normalize(FIELDS)["fields"], {"allow_delete": True})


def test_a_plugins_refusal_is_passed_on_short_and_only_for_its_fields():
    fields = S.normalize(FIELDS)["fields"]
    errs = S.plugin_errors(fields, {"errors": {"url": "no Nextcloud answered at " + "x" * 600, "evil": "x", "limit": 5}})
    assert list(errs) == ["url"] and len(errs["url"]) <= 300


# ------------------------------------------------------------------ through the gateway

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.main import app
from backend.plugins import registry
from backend.plugins.contracts import parse_provides
from backend.services.domain import ServiceManifest, ServiceRegistry

PORT = 8067
LOCAL = {"host": "127.0.0.1:8030"}


class FakePlugin:
    def __init__(self, settings_path="/plugin/settings"):
        self.settings_path, self.puts = settings_path, []
        self.values = {"allow_delete": False, "level": "b", "url": "https://cloud.example.org", "limit": 5,
                       "folders": ["/home/me/Documents"]}

    def answer(self):
        fields = [dict(f) for f in FIELDS["fields"]]
        for f in fields:
            if f["key"] in self.values:
                f["value"] = self.values[f["key"]]
        return {"fields": fields, "note": FIELDS["note"]}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert (request.url.host, request.url.port) == ("127.0.0.1", PORT)
        if request.url.path == "/plugin/status":
            return httpx.Response(200, json={"busy": False, **({"settings": self.settings_path} if self.settings_path else {})})
        if request.url.path == "/plugin/settings" and request.method == "GET":
            return httpx.Response(200, json=self.answer())
        if request.url.path == "/plugin/settings" and request.method == "PUT":
            body = json.loads(request.content)
            self.puts.append(body)
            if body["values"].get("url") == "https://down.example.org":
                return httpx.Response(400, json={"errors": {"url": "no Nextcloud answered there", "other": "x"},
                                                 "errors_i18n": {"de": {"url": "dort antwortete keine Nextcloud",
                                                                        "other": "x"}, "Bad": {"url": "x"}}})
            self.values.update({k: v for k, v in body["values"].items() if k != "app_password"})
            return httpx.Response(200, json=self.answer())
        return httpx.Response(404, json={"detail": request.url.path})


@pytest.fixture
def plugin(monkeypatch):
    from backend.routers import services as svc
    f = FakePlugin()
    m = ServiceManifest(id="notes", name="Notes", description="d", project_dir=Path("/x"), command=("./run.sh",),
                        env={}, port=PORT, bind="127.0.0.1", match=("notes",), identity="none", ui=False,
                        provides=parse_provides({"tools": {"mcp": "/mcp", "status": "/plugin/status", "gpu": "none"}}))
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([m], [], {}))
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(f))
    return f


def _client(peer="127.0.0.1"):
    return TestClient(app, client=(peer, 50000))


def test_the_dashboard_reads_and_changes_a_plugins_settings(plugin):
    c = _client()
    got = c.get("/api/plugins/notes/settings", headers=LOCAL).json()
    assert got["name"] == "Notes" and [f["key"] for f in got["fields"]][:2] == ["allow_delete", "level"]
    assert c.get("/api/plugins", headers=LOCAL).json()["plugins"][0]["status"]["settings"] == "/plugin/settings"
    r = c.put("/api/plugins/notes/settings", headers=LOCAL,
              json={"values": {"allow_delete": True, "app_password": "", "limit": 7}})
    assert r.status_code == 200, r.text
    assert plugin.puts == [{"values": {"allow_delete": True, "limit": 7}}]       # the empty secret: kept, not sent
    assert next(f for f in r.json()["fields"] if f["key"] == "allow_delete")["value"] is True


def test_bad_values_never_reach_the_plugin(plugin):
    r = _client().put("/api/plugins/notes/settings", headers=LOCAL, json={"values": {"allow_delete": "yes", "x": 1}})
    assert r.status_code == 400 and set(r.json()["detail"]["errors"]) == {"allow_delete", "x"}
    assert plugin.puts == []


def test_the_plugins_own_refusal_is_passed_on(plugin):
    r = _client().put("/api/plugins/notes/settings", headers=LOCAL, json={"values": {"url": "https://down.example.org"}})
    assert r.status_code == 400 and r.json()["detail"]["errors"] == {"url": "no Nextcloud answered there"}
    assert r.json()["detail"]["errors_i18n"] == {"de": {"url": "dort antwortete keine Nextcloud"}}


def test_only_the_owner_at_home_and_only_from_the_dashboard(plugin):
    assert _client().put("/api/plugins/notes/settings", headers={**LOCAL, "origin": "http://localhost:5173"},
                         json={"values": {"allow_delete": True}}).status_code == 403
    assert _client("192.168.1.7").get("/api/plugins/notes/settings", headers=LOCAL).status_code == 403
    assert plugin.puts == []


def test_a_plugin_without_settings_or_an_odd_address(plugin, monkeypatch):
    plugin.settings_path = None
    assert _client().get("/api/plugins/notes/settings", headers=LOCAL).status_code == 404
    plugin.settings_path = "http://evil.example/steal"
    assert _client().get("/api/plugins/notes/settings", headers=LOCAL).status_code == 404
    assert _client().get("/api/plugins/nope/settings", headers=LOCAL).status_code == 404
