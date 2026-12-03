"""/v1/messages and /v1/responses (backend/routers/llm_formats.py) against a fake llama-server on loopback: what goes
upstream (load fields out, thinking off unless asked), what comes back (its answers, events and errors as they are),
that the instance is counted as finished exactly once, and that plugin models are refused."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.cluster.service import Upstream
from backend.main import app
from backend.routers import gateway


class Fake(BaseHTTPRequestHandler):
    seen = []
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        Fake.seen.append((self.path, body))
        if Fake.status != 200:
            out, ctype = json.dumps({"type": "error", "error": {"type": "invalid_request_error",
                                                                "message": "bad"}}).encode(), "application/json"
        elif body.get("stream"):
            out, ctype = (b'event: message_start\ndata: {"type":"message_start"}\n\n'
                          b'event: content_block_delta\ndata: {"delta":{"text":"Hallo"}}\n\n'), "text/event-stream"
        else:
            out, ctype = json.dumps({"type": "message", "content": [{"type": "text", "text": "Sofia"}],
                                     "path": self.path}).encode(), "application/json"
        self.send_response(Fake.status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake(monkeypatch):
    Fake.seen, Fake.status = [], 200
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    calls = {"resolve": [], "ended": [], "kind": "node"}

    async def fake_resolve(model_name, **kw):
        calls["resolve"].append((model_name, kw))
        return Upstream(kind=calls["kind"], base=f"http://127.0.0.1:{srv.server_port}", label="m @ p", model="m")
    monkeypatch.setattr(gateway, "_resolve_upstream", fake_resolve)
    monkeypatch.setattr(gateway, "_begin_request", lambda up: None)
    monkeypatch.setattr(gateway, "_end_request", lambda up, keep: calls["ended"].append(keep))
    yield calls
    srv.shutdown()


def post(path, body, **kw):
    return TestClient(app, client=("127.0.0.1", 50000)).post(path, json=body, **kw)


MSG = {"model": "gemma", "max_tokens": 50, "messages": [{"role": "user", "content": "Hauptstadt Bulgariens?"}]}


def test_messages_relays_and_turns_thinking_off(fake):
    r = post("/v1/messages", {**MSG, "gpu_id": 0, "keep_alive": 60, "ctx_size": 8192})
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "Sofia"
    path, sent = Fake.seen[0]
    assert path == "/v1/messages"
    assert sent["messages"] == MSG["messages"] and sent["max_tokens"] == 50
    assert not {"gpu_id", "keep_alive", "ctx_size"} & set(sent)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    model, kw = fake["resolve"][0]
    assert model == "gemma" and kw["gpu_id"] == 0 and kw["ctx_size"] == 8192 and kw["keep_alive"] == 60
    assert fake["ended"] == [60]


def test_messages_thinking_enabled(fake):
    post("/v1/messages", {**MSG, "thinking": {"type": "enabled", "budget_tokens": 1000}})
    sent = Fake.seen[0][1]
    assert sent["thinking"] == {"type": "enabled", "budget_tokens": 1000}
    assert sent["chat_template_kwargs"]["enable_thinking"] is True


def test_an_explicit_enable_thinking_wins(fake):
    post("/v1/messages", {**MSG, "chat_template_kwargs": {"enable_thinking": True}})
    assert Fake.seen[0][1]["chat_template_kwargs"] == {"enable_thinking": True}


def test_messages_stream_comes_back_as_events(fake):
    r = post("/v1/messages", {**MSG, "stream": True})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "event: message_start" in r.text and "Hallo" in r.text
    assert len(fake["ended"]) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_upstream_errors_keep_status_and_body(fake, stream):
    Fake.status = 400
    r = post("/v1/messages", {**MSG, "stream": stream})
    assert r.status_code == 400 and r.json()["error"]["message"] == "bad"
    assert len(fake["ended"]) == 1


def test_responses_relays_with_reasoning(fake):
    post("/v1/responses", {"model": "gemma", "input": "Hi"})
    post("/v1/responses", {"model": "gemma", "input": "Hi", "reasoning": {"effort": "low"}})
    (p1, off), (_, on) = Fake.seen
    assert p1 == "/v1/responses" and off["input"] == "Hi"
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert on["reasoning"] == {"effort": "low"} and on["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.parametrize("path", ["/v1/messages/count_tokens", "/v1/responses/input_tokens"])
def test_token_counting_is_relayed(fake, path):
    body = MSG if "messages" in path else {"model": "gemma", "input": "Hi"}
    assert post(path, {**body, "stream": True}).status_code == 200      # never streamed
    assert Fake.seen[0][0] == path and len(fake["ended"]) == 1


def test_plugin_models_are_refused_without_starting_the_plugin(fake, monkeypatch):
    class P:
        name = "Strata"

    async def find(model):
        return (P, {"id": "strata"}) if model == "strata" else None
    monkeypatch.setattr(gateway.llm_plugins, "find", find)
    r = post("/v1/messages", {**MSG, "model": "strata"})
    assert r.status_code == 400 and "/v1/chat/completions" in r.json()["detail"]
    assert fake["resolve"] == [] and Fake.seen == [] and fake["ended"] == []


def test_a_plugin_upstream_found_later_is_refused_too(fake):
    fake["kind"] = "plugin"
    r = post("/v1/messages", MSG)
    assert r.status_code == 400 and Fake.seen == [] and fake["ended"] == []


@pytest.mark.parametrize("body,status", [({"messages": []}, 400), ({**MSG, "thinking": "yes"}, 400),
                                         ({**MSG, "gpu_id": "nonsense-gpu"}, 422), ({**MSG, "ctx_size": "big"}, 422)])
def test_bad_requests(fake, body, status):
    assert post("/v1/messages", body).status_code == status
    assert Fake.seen == []
