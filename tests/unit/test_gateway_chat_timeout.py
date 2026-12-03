"""A non-streamed chat that thinks long (2026-12-03: AREX-2 without an MTP head, ~8000 thinking tokens at ~38 t/s) ran
into the gateway's 180 s upstream limit: the caller got 502 "Upstream error: " (empty), and the timeout was retried
up to three times -- 4 x 180 s of GPU time for nothing. Now: a long limit (CHAT_UPSTREAM_TIMEOUT_S; the call stays
stoppable by its client or /v1/chat/cancel), and when it is reached a 504 that says so, without a retry."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.cluster.service import Upstream
from backend.main import app
from backend.routers import gateway


class Slow(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        Slow.calls += 1
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        time.sleep(1.5)
        try:
            self.send_response(200)
            self.end_headers()
        except OSError:
            pass

    def log_message(self, *a):
        pass


@pytest.fixture
def slow(monkeypatch):
    Slow.calls = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def resolve(model_name, **kw):
        return Upstream(kind="node", base=f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(gateway, "_resolve_upstream", resolve)
    monkeypatch.setattr(gateway, "_begin_request", lambda up: None)
    monkeypatch.setattr(gateway, "_end_request", lambda up, keep: None)
    monkeypatch.setattr(gateway, "CHAT_UPSTREAM_TIMEOUT_S", 0.3)
    yield
    srv.shutdown()


def test_the_limit_is_long_enough_for_long_thinking():
    assert gateway.CHAT_UPSTREAM_TIMEOUT_S >= 1200


def test_a_timeout_is_a_504_that_says_so_and_is_not_retried(slow):
    r = TestClient(app, client=("127.0.0.1", 50000)).post(
        "/v1/chat/completions", json={"model": "x", "messages": [{"role": "user", "content": "Hi"}], "retries": 3})
    assert r.status_code == 504
    assert "no answer within" in r.json()["detail"]
    assert Slow.calls == 1
