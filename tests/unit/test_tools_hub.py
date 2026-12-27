"""The tool hub through the real app (backend/routers/tools.py, backend/plugins/tools.py): a faked MCP plugin with a
read tool and an outward one; the owner's policy in a temp file. Rules themselves: test_tool_rules.py."""
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.plugins import registry, tool_rules as R, tools as hub
from backend.plugins.contracts import parse_provides
from backend.services.domain import ServiceManifest, ServiceRegistry

client = TestClient(app, client=("127.0.0.1", 50000))
PORT = 8091


class FakeMcp:
    """A tools plugin speaking MCP over streamable HTTP; answers tools/call with JSON or as server-sent events."""

    def __init__(self):
        self.calls = []
        self.persons = []
        self.sse = False
        self.sessions = 0

    async def ensure_running(self, p, timeout_s=40.0):
        return True

    files = {}                     # id -> (content-type, bytes) the plugin's /files endpoint serves

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/files/"):
            self.calls.append({"file": request.url.path})
            hit = self.files.get(request.url.path[len("/files/"):])
            if hit is None:
                return httpx.Response(404, json={"detail": "no such file"})
            return httpx.Response(200, content=hit[1], headers={"content-type": hit[0],
                                                                 "content-disposition": 'attachment; filename="p.png"'})
        assert request.url.path == "/mcp"
        msg = json.loads(request.content)
        if msg.get("method") == "initialize":
            self.sessions += 1
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": {
                "protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake"}}},
                headers={"Mcp-Session-Id": f"s{self.sessions}"})
        if "id" not in msg:
            return httpx.Response(202)
        assert request.headers.get("mcp-session-id") == f"s{self.sessions}"
        if msg["method"] == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": [
                {"name": "web_search", "title": "Search the web", "description": "d",
                 "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}, "risk": "read"},
                {"name": "send_mail", "description": "sends", "inputSchema": {"type": "object"},
                 "risk": "external"},
                {"name": "mystery"},                                   # no risk: counts as execute
                {"name": "really_send", "description": "sends", "inputSchema": {"type": "object"}, "risk": "external",
                 "confirm": "always"},
                {"name": "bad name!"}]}})
        if msg["method"] == "tools/call":
            self.calls.append(msg["params"])
            self.persons.append(request.headers.get("x-person-test"))
            result = {"content": [{"type": "text", "text": f"ran {msg['params']['name']}"}],
                      "structuredContent": {"args": msg["params"]["arguments"]}, "isError": False}
            answer = {"jsonrpc": "2.0", "id": msg["id"], "result": result}
            if self.sse:
                return httpx.Response(200, text=f"event: message\ndata: {json.dumps(answer)}\n\n",
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=answer)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "x"}})


def _manifest(files=False):
    provides = {"tools": {"mcp": "/mcp", "files": "/files"}} if files else {"tools": {"mcp": "/mcp"}}
    return ServiceManifest(id="search-plugin", name="search", description="d", project_dir=Path("/x"),
                           command=("./run.sh",), env={}, port=PORT, bind="127.0.0.1", match=("x",), identity="none",
                           ui=False, provides=parse_provides(provides))


@pytest.fixture
def fake(monkeypatch, tmp_path):
    from backend.routers import services as svc
    f = FakeMcp()
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([_manifest()], [], {}))
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(f))
    monkeypatch.setattr(registry, "ensure_running", f.ensure_running)
    monkeypatch.setattr(hub, "_cache", (0.0, [], []))
    monkeypatch.setattr(hub, "POLICY_FILE", tmp_path / "tool_policy.json")
    monkeypatch.setattr(hub, "CONFIRMATIONS", R.Confirmations())
    return f


def _switch(**modes):
    r = client.put("/api/tools/policy", json={"tools": modes})
    assert r.status_code == 200, r.text
    return r.json()


def test_catalog_lists_every_tool_switched_off(fake):
    r = client.get("/v1/tools")
    assert r.status_code == 200
    rows = {t["id"]: t for t in r.json()["data"]}
    assert set(rows) == {"web_search", "send_mail", "mystery", "really_send"}
    assert rows["mystery"]["risk"] == "execute"
    assert all(t["mode"] == "off" and t["provider"] == "search-plugin" for t in rows.values())
    assert any("bad name" in e for e in r.json()["errors"])
    assert client.get("/v1/tools?enabled=true").json()["data"] == []


def test_a_switched_off_tool_never_reaches_the_plugin(fake):
    r = client.post("/v1/tools/call", json={"name": "web_search", "arguments": {"q": "x"}})
    assert r.status_code == 403
    assert fake.calls == []
    assert client.post("/v1/tools/call", json={"name": "nope"}).status_code == 404


def test_auto_runs_at_once(fake):
    _switch(web_search="auto")
    fake.sse = True
    r = client.post("/v1/tools/call", json={"name": "web_search", "arguments": {"q": "weather"}})
    assert r.status_code == 200
    assert r.json() == {"status": "done", "result": {"content": [{"type": "text", "text": "ran web_search"}],
                                                      "structuredContent": {"args": {"q": "weather"}},
                                                      "isError": False}}
    assert fake.calls == [{"name": "web_search", "arguments": {"q": "weather"}}]


def test_ask_waits_for_the_persons_yes_and_runs_the_stored_call_once(fake):
    _switch(send_mail="ask")
    r = client.post("/v1/tools/call", json={"name": "send_mail", "arguments": {"to": "a@example.org"}})
    assert r.status_code == 202
    c = r.json()["confirmation"]
    assert c["state"] == "pending" and c["arguments"] == {"to": "a@example.org"}
    assert fake.calls == []
    assert [x["id"] for x in client.get("/v1/tools/confirmations").json()["data"]] == [c["id"]]
    r = client.post(f"/v1/tools/confirmations/{c['id']}", json={"allow": True})
    assert r.status_code == 200 and r.json()["state"] == "done"
    assert r.json()["result"]["content"][0]["text"] == "ran send_mail"
    assert fake.calls == [{"name": "send_mail", "arguments": {"to": "a@example.org"}}]
    assert client.post(f"/v1/tools/confirmations/{c['id']}", json={"allow": True}).status_code == 409
    assert len(fake.calls) == 1
    assert client.get(f"/v1/tools/confirmations/{c['id']}").json()["state"] == "done"


def test_a_no_runs_nothing(fake):
    _switch(send_mail="ask")
    c = client.post("/v1/tools/call", json={"name": "send_mail", "arguments": {}}).json()["confirmation"]
    assert client.post(f"/v1/tools/confirmations/{c['id']}", json={"allow": False}).json()["state"] == "declined"
    assert fake.calls == []


def test_switched_off_after_asking_is_not_run(fake):
    _switch(send_mail="ask")
    c = client.post("/v1/tools/call", json={"name": "send_mail", "arguments": {}}).json()["confirmation"]
    _switch(send_mail="off")
    r = client.post(f"/v1/tools/confirmations/{c['id']}", json={"allow": True})
    assert r.json()["state"] == "failed" and "switched off" in r.json()["result"]["content"][0]["text"]
    assert fake.calls == []


def test_another_persons_confirmation_does_not_exist(fake, monkeypatch):
    from backend.routers import media
    _switch(send_mail="ask")
    monkeypatch.setattr(media, "PERSON_HEADER", "X-Test-Person")
    c = client.post("/v1/tools/call", json={"name": "send_mail", "arguments": {}},
                    headers={"X-Test-Person": "anna"}).json()["confirmation"]
    r = client.post(f"/v1/tools/confirmations/{c['id']}", json={"allow": True}, headers={"X-Test-Person": "ben"})
    assert r.status_code == 404
    assert client.get("/v1/tools/confirmations", headers={"X-Test-Person": "ben"}).json()["data"] == []
    assert fake.calls == []


def test_bad_bodies(fake):
    for body in ({}, {"name": "web_search", "arguments": [1]}, {"name": "web_search", "x": 1}):
        assert client.post("/v1/tools/call", json=body).status_code == 400
    assert client.post("/v1/tools/confirmations/abc", json={"allow": "yes"}).status_code == 400
    assert client.put("/api/tools/policy", json={"tools": {"web_search": "always"}}).status_code == 400


def test_only_the_owner_at_home_switches_tools(fake, monkeypatch):
    from backend.plugins import install
    monkeypatch.setattr(install, "DELEGATED_HEADERS", ["x-acting-for"])
    r = client.put("/api/tools/policy", json={"tools": {"web_search": "auto"}}, headers={"X-Acting-For": "anna"})
    assert r.status_code == 403
    assert client.get("/api/tools/policy").json() == {"tools": {}}


def test_policy_is_kept_in_its_file(fake):
    _switch(web_search="auto", send_mail="ask")
    assert json.loads(hub.POLICY_FILE.read_text()) == {"tools": {"send_mail": "ask", "web_search": "auto"}}
    _switch(web_search="off")
    assert client.get("/api/tools/policy").json() == {"tools": {"send_mail": "ask"}}


# ---------------------------------------------------------------- MCP for agents

def _rpc(method, params=None, rid=1, headers=None):
    r = client.post("/v1/tools/mcp", json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}},
                    headers=headers or {})
    assert r.status_code == 200, r.text
    return r.json()["result"]


def test_mcp_lists_only_switched_on_tools_and_never_a_way_to_confirm(fake):
    _switch(web_search="auto", send_mail="ask")
    names = [t["name"] for t in _rpc("tools/list")["tools"]]
    assert set(names) == {"web_search", "send_mail", "hub_confirmation_status"}
    assert not any("confirm" in n and n != "hub_confirmation_status" for n in names)


def test_mcp_call_and_confirmation_status(fake):
    _switch(web_search="auto", send_mail="ask")
    res = _rpc("tools/call", {"name": "web_search", "arguments": {"q": "x"}})
    assert res["content"][0]["text"] == "ran web_search" and res["isError"] is False
    res = _rpc("tools/call", {"name": "send_mail", "arguments": {"to": "a@example.org"}})
    cid = res["structuredContent"]["confirmation_id"]
    assert res["structuredContent"]["status"] == "needs_confirmation"
    assert [c["name"] for c in fake.calls] == ["web_search"]
    st = _rpc("tools/call", {"name": "hub_confirmation_status", "arguments": {"id": cid}})
    assert st["structuredContent"]["state"] == "pending"
    client.post(f"/v1/tools/confirmations/{cid}", json={"allow": True})
    st = _rpc("tools/call", {"name": "hub_confirmation_status", "arguments": {"id": cid}})
    assert st["structuredContent"]["state"] == "done"


def test_mcp_refusals_are_tool_errors(fake):
    res = _rpc("tools/call", {"name": "web_search", "arguments": {}})
    assert res["isError"] is True and "switched off" in res["content"][0]["text"]
    assert fake.calls == []


def test_a_tool_that_always_asks_asks_even_when_set_to_auto(fake):
    _switch(really_send="auto")
    row = next(t for t in client.get("/v1/tools").json()["data"] if t["id"] == "really_send")
    assert row["mode"] == "ask" and row["always_ask"] is True
    r = client.post("/v1/tools/call", json={"name": "really_send", "arguments": {}})
    assert r.status_code == 202 and fake.calls == []


def test_catalog_asks_the_plugins_side_by_side(monkeypatch):
    # Found live 2026-12-11: one plugin that wouldn't start held up the whole list. Two slow plugins take as long as one.
    import asyncio
    import time
    from types import SimpleNamespace

    slow = [SimpleNamespace(id="a"), SimpleNamespace(id="b")]
    monkeypatch.setattr(registry, "providers", lambda cap: slow)
    monkeypatch.setattr(hub, "_cache", (0.0, [], []))

    async def ask(p):
        await asyncio.sleep(1.0)
        return [], [f"{p.id}: not reachable"]

    monkeypatch.setattr(hub, "_ask_catalog", ask)
    t0 = time.monotonic()
    entries, errors = asyncio.run(hub.catalog(fresh=True))
    assert time.monotonic() - t0 < 1.8
    assert errors == ["a: not reachable", "b: not reachable"]          # in the plugins' order



# ---- files a tool downloaded (fetch_file): the hub passes only text, the bytes come from GET /v1/tools/files/... ----

FID = "AbCdEfGhIjKlMnOpQrStUvWxYz012345"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50


@pytest.fixture
def with_files(fake, monkeypatch):
    from backend.routers import services as svc
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([_manifest(files=True)], [], {}))
    fake.files = {FID: ("image/png", PNG)}
    return fake


def test_a_downloaded_file_comes_through_the_gateway(with_files):
    r = client.get(f"/v1/tools/files/search-plugin/{FID}")
    assert r.status_code == 200 and r.content == PNG
    assert r.headers["content-type"] == "image/png" and r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["content-disposition"].startswith("attachment")


def test_files_only_from_a_plugin_that_declares_them(fake):
    fake.files = {FID: ("image/png", PNG)}
    assert client.get(f"/v1/tools/files/search-plugin/{FID}").status_code == 404
    assert fake.calls == []


def test_odd_ids_and_unknown_plugins_never_reach_a_plugin(with_files):
    for path in (f"/v1/tools/files/nobody/{FID}", "/v1/tools/files/search-plugin/short",
                 "/v1/tools/files/search-plugin/" + "a" * 100, "/v1/tools/files/search-plugin/..%2F..%2Fmcp"):
        assert client.get(path).status_code in (404, 422), path
    assert with_files.calls == []
    assert client.get("/v1/tools/files/search-plugin/" + "Z" * 32).status_code == 404     # asked, not there


def test_only_pictures_pdfs_and_office_documents_pass(with_files):
    with_files.files[FID] = ("text/html", b"<script>alert(1)</script>")
    assert client.get(f"/v1/tools/files/search-plugin/{FID}").status_code == 502
    pptx = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    with_files.files[FID] = (pptx, b"PK\x03\x04" + b"0" * 40)                 # owner 2026-12-11: also pptx
    r = client.get(f"/v1/tools/files/search-plugin/{FID}")
    assert r.status_code == 200 and r.headers["content-type"] == pptx
    with_files.files[FID] = (pptx, b"<html><script>alert(1)</script>")         # a page passed off as a document
    assert client.get(f"/v1/tools/files/search-plugin/{FID}").status_code == 502


def test_a_tool_answer_naming_a_file_gets_its_gateway_address(with_files, monkeypatch):
    _switch(web_search="auto")
    real = FakeMcp.__call__

    def answer_with_file(self, request):
        if request.url.path == "/mcp" and json.loads(request.content).get("method") == "tools/call":
            msg = json.loads(request.content)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": {
                "content": [{"type": "text", "text": "got it"}],
                "structuredContent": {"name": "p.png", "file": {"id": FID}}, "isError": False}})
        return real(self, request)
    monkeypatch.setattr(FakeMcp, "__call__", answer_with_file)
    r = client.post("/v1/tools/call", json={"name": "web_search", "arguments": {}})
    assert r.json()["result"]["structuredContent"]["file"] == {"id": FID,
                                                               "url": f"/v1/tools/files/search-plugin/{FID}"}

