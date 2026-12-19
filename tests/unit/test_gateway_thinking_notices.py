"""Thinking asked for wrongly, through the real app against a fake llama-server (rules: test_thinking_rules.py): what
reaches the model, the X-AI-Serve-Notice the caller gets back, and the 400 where the meaning isn't clear -- on
/v1/chat/completions (streamed, plain, structured) and /v1/responses."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.cluster.service import Upstream
from backend.main import app
from backend.routers import gateway
from backend.thinking_rules import ModelThinking

SEEN = []
GLIMMER = ModelThinking(levels=("low", "medium", "high", "xhigh"), reads_effort=True, thinks=True, effort_off="low")


class FakeUpstream(BaseHTTPRequestHandler):
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))))
        if SEEN[-1].get("stream"):
            body, ctype = b'data: {"choices":[{"delta":{"content":"Hallo"}}]}\n\ndata: [DONE]\n\n', "text/event-stream"
        elif self.path == "/v1/responses":
            body, ctype = json.dumps({"object": "response", "output": []}).encode(), "application/json"
        else:
            body = json.dumps({"choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "{\"a\": 1}"}}]}).encode()
            ctype = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def client(monkeypatch):
    SEEN.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def fake_resolve(model_name, **kw):
        return Upstream(kind="node", base=f"http://127.0.0.1:{srv.server_port}", label="glimmer.gguf")
    monkeypatch.setattr(gateway, "_resolve_upstream", fake_resolve)
    monkeypatch.setattr(gateway, "_model_thinking", lambda up: GLIMMER)
    monkeypatch.setattr(gateway, "_begin_request", lambda up: None)
    monkeypatch.setattr(gateway, "_end_request", lambda up, keep: None)
    yield TestClient(app, client=("127.0.0.1", 50000))
    srv.shutdown()


MSG = [{"role": "user", "content": "Hi"}]
CASES = [{"stream": True}, {"stream": False},
         {"stream": False, "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}}]


@pytest.mark.parametrize("extra", CASES, ids=["stream", "plain", "structured"])
def test_none_on_glimmer_becomes_low_and_the_caller_is_told(client, extra):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "reasoning_effort": "none", **extra})
    assert r.status_code == 200, r.text
    assert SEEN[-1]["reasoning_effort"] == "low" and SEEN[-1]["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert "lowest" in r.headers["x-ai-serve-notice"]


@pytest.mark.parametrize("extra", CASES, ids=["stream", "plain", "structured"])
def test_a_correct_call_gets_no_notice(client, extra):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "reasoning_effort": "high", **extra})
    assert r.status_code == 200 and "x-ai-serve-notice" not in r.headers
    assert SEEN[-1]["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "high"}


def test_nothing_asked_sends_the_models_off(client):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG})
    assert SEEN[-1]["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "low"}
    assert "reasoning_effort" not in SEEN[-1] and "x-ai-serve-notice" not in r.headers


def test_an_unknown_level_is_a_400_naming_the_levels_and_nothing_goes_upstream(client):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "reasoning_effort": "turbo"})
    assert r.status_code == 400 and "low, medium, high, xhigh" in r.text and not SEEN


def test_responses_effort_none_on_glimmer_becomes_low(client):
    r = client.post("/v1/responses", json={"model": "x", "input": "Hi", "reasoning": {"effort": "none"}})
    assert r.status_code == 200, r.text
    assert SEEN[-1]["reasoning"] == {"effort": "low"} and SEEN[-1]["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert "lowest" in r.headers["x-ai-serve-notice"]


def test_browser_callers_may_read_the_notice(client):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "reasoning_effort": "none"},
                    headers={"Origin": "http://127.0.0.1:8030"})
    assert "x-ai-serve-notice" in r.headers.get("access-control-expose-headers", "").lower()


def test_none_on_a_model_switched_by_enable_thinking_is_taken_out_not_sent(client, monkeypatch):
    qwen38 = ModelThinking(levels=("low", "medium", "high", "xhigh"), reads_effort=True, thinks=True,
                           enable_switch=True)
    monkeypatch.setattr(gateway, "_model_thinking", lambda up: qwen38)
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "reasoning_effort": "none"})
    assert r.status_code == 200 and "reasoning_effort" not in SEEN[-1]
    assert SEEN[-1]["chat_template_kwargs"] == {"enable_thinking": False} and r.headers["x-ai-serve-notice"]
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "reasoning_effort": "medium"})
    assert SEEN[-1]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "medium"}
