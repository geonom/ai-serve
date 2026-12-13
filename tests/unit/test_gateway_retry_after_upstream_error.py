"""A retry after an upstream failure resends the request as it was (found on the test Mac, 2026-12-13).

Splash crashed while starting, the plugin answered 503 with Splash's last log lines, and the gateway's next try
appended "Your previous response failed validation: <those log lines>. Please output valid JSON." -- a 29-token
prompt reached the model with 472 tokens and the answer came back wrapped in JSON. A failed start, a 503 or a broken
connection says nothing about the model's answer, so the retry carries no note. Only llama.cpp's rejection of the
model's own tool-call output (an HTTP error too) still gets its note."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.cluster.service import Upstream
from backend.main import app
from backend.routers import gateway

SEEN = []
FAILURES = []          # (status, error text) answered before the first success


class FakeUpstream(BaseHTTPRequestHandler):
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))))
        if FAILURES:
            status, text = FAILURES.pop(0)
            body = json.dumps({"detail": text}).encode()
        else:
            status = 200
            body = json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "Paris."}}]}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def client(monkeypatch):
    SEEN.clear()
    FAILURES.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def fake_resolve(model_name, **kw):
        return Upstream(kind="node", base=f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(gateway, "_resolve_upstream", fake_resolve)
    monkeypatch.setattr(gateway, "_begin_request", lambda up: None)
    monkeypatch.setattr(gateway, "_end_request", lambda up, keep: None)
    yield TestClient(app, client=("127.0.0.1", 50000))
    srv.shutdown()


MSG = [{"role": "user", "content": "Hauptstadt von Frankreich?"}]
CRASH = "Splash stopped while starting (code 1); its last lines:\nmemory plan: 14.3 GB weights, 2.9 GB arenas"
ROUTES = [("/v1/chat/completions", {"model": "m", "messages": MSG}),
          ("/api/chat/completions", {"model": "m", "messages": MSG, "retries": 2})]


@pytest.mark.parametrize("path,body", ROUTES, ids=["openai", "unified"])
@pytest.mark.parametrize("status", [503, 500, 502])
def test_a_failed_upstream_is_retried_unchanged(client, path, body, status):
    FAILURES.append((status, CRASH))
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert len(SEEN) == 2
    assert SEEN[1]["messages"] == SEEN[0]["messages"] == MSG


@pytest.mark.parametrize("path,body", ROUTES, ids=["openai", "unified"])
def test_a_rejected_tool_call_still_gets_its_note(client, path, body):
    FAILURES.append((500, "The model produced output that does not match the expected peg-gemma4 format"))
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    assert len(SEEN) == 2
    assert SEEN[1]["messages"][:-1] == MSG and "exactly ONE tool per turn" in SEEN[1]["messages"][-1]["content"]


@pytest.mark.parametrize("path,body", ROUTES, ids=["openai", "unified"])
def test_no_room_is_not_retried(client, path, body):
    # 507 = the model server has no room (ai-serve's own answer for it; a plugin like Splash sends it when memory is
    # short). Trying again at once only repeats a long start (test Mac 2026-12-13: 4 starts of 35-50 s each, on top of
    # the plugin's own tries); the caller decides when to try again.
    FAILURES.append((507, "Splash couldn't start: not enough free memory"))
    r = client.post(path, json=body)
    assert r.status_code == 507 and "not enough free memory" in r.text
    assert len(SEEN) == 1
