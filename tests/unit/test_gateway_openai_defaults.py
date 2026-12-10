"""A chat that names no max_tokens or temperature passes none on (2026-12-10, owner: "Ja, gateway so ändern bitte").

The gateway used to fill in max_tokens 2048 and temperature 0.7. OpenAI and llama-server read a missing max_tokens as
"until the context ends" and a missing temperature as the server's/model's own default. Hermes Agent sends no
max_tokens in its one-shot mode; Qwen3.8 wrote a whole source file in one tool call, the reply was cut at 2048 tokens,
and Hermes ended the run. What the caller does send still goes through unchanged."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.cluster.service import Upstream
from backend.main import app
from backend.routers import gateway

SEEN = []


class FakeUpstream(BaseHTTPRequestHandler):
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))))
        if SEEN[-1].get("stream"):
            body, ctype = b'data: {"choices":[{"delta":{"content":"Hallo"}}]}\n\ndata: [DONE]\n\n', "text/event-stream"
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
        return Upstream(kind="node", base=f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(gateway, "_resolve_upstream", fake_resolve)
    monkeypatch.setattr(gateway, "_begin_request", lambda up: None)
    monkeypatch.setattr(gateway, "_end_request", lambda up, keep: None)
    yield TestClient(app, client=("127.0.0.1", 50000))
    srv.shutdown()


MSG = [{"role": "user", "content": "Hi"}]
CASES = [{"stream": True}, {"stream": False}, {"stream": False, "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}}]


@pytest.mark.parametrize("extra", CASES, ids=["stream", "plain", "structured"])
def test_nothing_named_nothing_passed_on(client, extra):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, **extra})
    assert r.status_code == 200, r.text
    assert "max_tokens" not in SEEN[-1] and "temperature" not in SEEN[-1]


@pytest.mark.parametrize("extra", CASES, ids=["stream", "plain", "structured"])
def test_what_the_caller_names_goes_through(client, extra):
    r = client.post("/v1/chat/completions",
                    json={"model": "x", "messages": MSG, "max_tokens": 77, "temperature": 0.2, **extra})
    assert r.status_code == 200, r.text
    assert SEEN[-1]["max_tokens"] == 77 and SEEN[-1]["temperature"] == 0.2


def test_the_newer_openai_name_is_not_overridden(client):
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": MSG, "max_completion_tokens": 55})
    assert r.status_code == 200, r.text
    assert SEEN[-1]["max_completion_tokens"] == 55 and "max_tokens" not in SEEN[-1]


# --- OpenAI's JSON mode (2026-12-10, owner: "json_object auch so beheben") ----------------------------------------
# response_format {"type": "json_object"} was taken for a JSON schema: 'json_object' is not a schema type, so every
# answer failed validation and the caller got 422 after four tries. Now: JSON mode upstream, the answer must parse as
# JSON (any JSON object), no schema. {"type": "text"} means plain text. The json_schema form and ai-serve's own bare
# schema stay as they were.

from backend.response_processing import process_completion_response, structured_output  # noqa: E402

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def test_what_each_response_format_asks_for():
    assert structured_output(None) == (None, None, False)
    assert structured_output({"type": "text"}) == (None, None, False)
    assert structured_output({"type": "json_object"}) == ({"type": "json_object"}, None, True)
    wrapped = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
    bare = structured_output(SCHEMA)
    assert structured_output(wrapped) == bare
    assert bare == ({"type": "json_schema", "json_schema": {"name": "structured_schema", "strict": True,
                                                              "schema": SCHEMA}}, SCHEMA, True)


def test_json_mode_checks_only_that_it_is_json():
    ok = process_completion_response({"content": '{"anything": [1, 2]}'}, False, {"type": "json_object"}, "stop")
    assert ok[2] == {"anything": [1, 2]}
    with pytest.raises(ValueError):
        process_completion_response({"content": "Hallo"}, False, {"type": "json_object"}, "stop")
    assert process_completion_response({"content": "Hallo"}, False, {"type": "text"}, "stop")[2] is None


def test_json_mode_goes_upstream_as_json_mode(client):
    r = client.post("/v1/chat/completions",
                    json={"model": "x", "messages": MSG, "response_format": {"type": "json_object"}})
    assert r.status_code == 200, r.text
    assert SEEN[-1]["response_format"] == {"type": "json_object"}


def test_text_format_is_a_plain_chat_and_may_stream(client):
    r = client.post("/v1/chat/completions",
                    json={"model": "x", "messages": MSG, "stream": True, "response_format": {"type": "text"}})
    assert r.status_code == 200 and "Hallo" in r.text
    assert SEEN[-1]["stream"] is True and "response_format" not in SEEN[-1]
