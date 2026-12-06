"""The server without an installation's own additions is for the owner only; with additions, their hooks run after
the policy and can only refuse, limit and add (playground/additions.py)."""
import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from playground import additions as additions_mod
from playground.additions import Additions, Limited, Refusal
from playground.server import make_server

HITS = []


class FakeGateway(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _answer(self):
        n = int(self.headers.get("Content-Length") or 0)
        HITS.append((self.command, self.path, dict(self.headers.items()), self.rfile.read(n) if n else b""))
        body = json.dumps({"ok": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer


@pytest.fixture
def gateway():
    gw = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    HITS.clear()
    yield f"http://127.0.0.1:{gw.server_address[1]}"
    gw.shutdown()


def playground(monkeypatch, tmp_path, gateway, adds):
    monkeypatch.setattr(additions_mod, "load", lambda root, gw: adds)
    srv = make_server(0, gateway, data_dir=str(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def req(srv, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_without_additions_only_the_owner(monkeypatch, tmp_path, gateway):
    monkeypatch.setenv("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN", "me@example.org")
    srv = playground(monkeypatch, tmp_path, gateway, Additions())
    try:
        assert req(srv, "GET", "/sw/me")[0] == 200
        assert json.loads(req(srv, "GET", "/sw/me")[1])["at_home"] is True
        for headers in ({"Tailscale-User-Login": "someone@example.org"}, {"Tailscale-Funnel-Request": "?1"},
                        {"X-Some-Proxy-Identity": "eyJ"}, {"X-Proxy-Jwt-Assertion": "eyJ"},
                        {"Origin": "https://evil.example.org"}, {"Host": "evil.example.org"}):
            for m, p in (("GET", "/sw/me"), ("GET", "/sw/gallery"), ("GET", "/api/models"), ("POST", "/v1/chat/completions")):
                assert req(srv, m, p, body=b"{}" if m == "POST" else None, headers=headers)[0] == 401, (headers, p)
        assert HITS == []                                   # nothing of it reached the gateway
        st, page = req(srv, "GET", "/")
        assert st == 200 and b"private/" not in page and b"<!-- additions:early -->" in page
        assert req(srv, "GET", "/sw/admin/quotas")[0] == 404   # nothing beyond the owner's own pages
    finally:
        srv.shutdown()


class Strict(Additions):
    def __init__(self):
        self.after = []

    def before_call(self, person, method, path, body):
        if path == "/v1/images/generations":
            raise Refusal(403, "not you")
        if path == "/api/ocr":
            raise Limited("enough for today")
        return b'{"changed": true}', "token"

    def after_call(self, token, method, path, status, seconds):
        self.after.append((token, path, status))

    def call_headers(self, person, target):
        return {"X-Extra": "1"}

    def handle(self, handler, person, method, path, query):
        if path == "/sw/extra":
            handler._json_out(200, {"extra": True})
            return True
        return False

    def page(self):
        return {"styles": ["private/x.css"], "early": ["private/a.js"], "late": ["private/b.js?v=1"]}


def test_hooks_refuse_limit_and_add(monkeypatch, tmp_path, gateway):
    adds = Strict()
    srv = playground(monkeypatch, tmp_path, gateway, adds)
    try:
        assert req(srv, "POST", "/v1/images/generations", b"{}")[0] == 403
        assert req(srv, "POST", "/api/ocr", b"{}")[0] == 429
        assert HITS == []
        assert req(srv, "POST", "/v1/chat/completions", b'{"x": 1}')[0] == 200
        assert HITS[-1][3] == b'{"changed": true}' and HITS[-1][2].get("X-Extra") == "1"
        assert adds.after == [("token", "/v1/chat/completions", 200)]
        assert req(srv, "POST", "/api/start", b"{}")[0] == 403    # the policy comes first, hooks can't widen it
        assert len(HITS) == 1
        assert json.loads(req(srv, "GET", "/sw/extra")[1]) == {"extra": True}
        page = req(srv, "GET", "/")[1].decode()
        assert '<link rel="stylesheet" href="private/x.css">' in page
        assert page.index('src="private/a.js"') < page.index('src="app.js')
        assert page.index('src="help.js') < page.index('src="private/b.js?v=1"')
    finally:
        srv.shutdown()


def test_load_without_a_private_package_gives_the_defaults(monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "playground.private" else real(name, *a))
    assert type(additions_mod.load("/nonexistent", ("127.0.0.1", 9))) is Additions
