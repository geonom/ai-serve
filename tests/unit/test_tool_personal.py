"""Tools that read the owner's own data (owner 2026-12-11: data sources apart from abilities, as far as possible).
A plugin marks such a tool `"personal": true` (and says what it reads); agents through the MCP endpoint -- typically
Claude Code and the like, whose model usually runs at an outside service -- neither see nor run them unless the owner
allows it with its own switch. The assistant and apps on /v1/tools/call use ai-serve's models and get them as before."""
import json

import httpx
import pytest

from backend.plugins import tool_rules as R
from backend.plugins.contracts import normalize_catalog

NOTES = {"id": "nc_notes_get_note", "risk": "read", "available": True, "personal": True,
         "reads": "your Nextcloud notes"}
MAP = {"id": "map_route", "risk": "external", "available": True, "personal": False}


def test_the_catalog_carries_personal_and_what_it_reads():
    entries, errors = normalize_catalog("tools", "nextcloud", {"tools": [
        {"name": "nc_notes_get_note", "risk": "read", "personal": True, "reads": "your Nextcloud notes " + "x" * 300},
        {"name": "map_route", "risk": "external", "personal": "yes"},
        {"name": "old_tool", "risk": "read"}]})
    assert not errors
    by = {e["id"]: e for e in entries}
    assert by["nc_notes_get_note"]["personal"] is True and len(by["nc_notes_get_note"]["reads"]) <= 160
    assert by["map_route"]["personal"] is False and by["old_tool"]["personal"] is False   # only a real true counts


def test_through_the_hub_a_personal_tool_runs_as_the_owner_set_it():
    policy = R.ToolPolicy({"nc_notes_get_note": "auto"})
    assert R.decide(NOTES, policy) == "call"
    assert R.decide(NOTES, policy, channel="hub") == "call"


def test_through_mcp_personal_tools_are_refused_until_the_owner_allows_it():
    policy = R.ToolPolicy({"nc_notes_get_note": "auto", "map_route": "auto"})
    with pytest.raises(R.ToolRefusal) as e:
        R.decide(NOTES, policy, channel="mcp")
    assert e.value.status == 403 and "personal" in e.value.detail
    assert R.decide(MAP, policy, channel="mcp") == "call"
    allowed = R.ToolPolicy({"nc_notes_get_note": "auto"}, personal_outside=True)
    assert R.decide(NOTES, allowed, channel="mcp") == "call"
    assert R.offered(NOTES, policy, "mcp") is False and R.offered(MAP, policy, "mcp") is True
    assert R.offered(NOTES, allowed, "mcp") is True


def test_the_switch_is_kept_in_the_policy_and_off_by_default():
    p, errors = R.ToolPolicy.parse({"tools": {"a": "auto"}, "personal_outside": True})
    assert not errors and p.personal_outside is True and p.to_json() == {"tools": {"a": "auto"}, "personal_outside": True}
    assert R.ToolPolicy.parse({"tools": {}})[0].personal_outside is False
    assert R.ToolPolicy.parse({"tools": {}, "personal_outside": "yes"})[0].personal_outside is False


def test_changing_it_goes_through_the_same_update():
    assert R.parse_policy_update({"personal_outside": True}) == {}
    assert R.parse_policy_switches({"personal_outside": True}) == {"personal_outside": True}
    assert R.parse_policy_switches({"tools": {"a": "ask"}}) == {}
    with pytest.raises(R.ToolRefusal):
        R.parse_policy_switches({"personal_outside": "true"})
    with pytest.raises(R.ToolRefusal):
        R.parse_policy_update({"nothing": 1})


# ------------------------------------------------------------------ through the real endpoints

from tests.unit.test_tools_hub import client, fake  # noqa: E402,F401 -- the faked MCP plugin and its fixture


def _mcp(method, params=None):
    r = client.post("/v1/tools/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    return r.json()["result"]


def _personal_web_search(fake):
    orig = fake.__class__.__call__

    def call(self, request):
        r = orig(self, request)
        body = json.loads(request.content) if request.url.path == "/mcp" else {}
        if body.get("method") == "tools/list":
            data = json.loads(r.content)
            for t in data["result"]["tools"]:
                if t["name"] == "web_search":
                    t.update(personal=True, reads="your notes")
            return httpx.Response(200, json=data)
        return r
    return call


def test_mcp_neither_shows_nor_runs_a_personal_tool_until_allowed(fake, monkeypatch):
    monkeypatch.setattr(type(fake), "__call__", _personal_web_search(fake))
    assert client.put("/api/tools/policy", json={"tools": {"web_search": "auto"}}).status_code == 200
    row = next(t for t in client.get("/v1/tools").json()["data"] if t["id"] == "web_search")
    assert row["personal"] is True and row["reads"] == "your notes"
    assert "web_search" not in [t["name"] for t in _mcp("tools/list")["tools"]]
    refused = _mcp("tools/call", {"name": "web_search", "arguments": {"q": "x"}})
    assert refused["isError"] is True and fake.calls == []
    # the assistant's way (hub) gets it as the owner set it
    assert client.post("/v1/tools/call", json={"name": "web_search", "arguments": {"q": "x"}}).status_code == 200
    # the owner allows personal tools for MCP agents too
    r = client.put("/api/tools/policy", json={"personal_outside": True})
    assert r.status_code == 200 and r.json()["personal_outside"] is True
    assert "web_search" in [t["name"] for t in _mcp("tools/list")["tools"]]
    assert _mcp("tools/call", {"name": "web_search", "arguments": {"q": "y"}})["isError"] is False
