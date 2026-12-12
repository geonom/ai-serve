"""The answers clients read from /v1 (docs/contracts/v1.md) -- the shapes an OpenAI client library, LiteLLM, the
Playground and the owner's apps parse. A fake llama-server stands in for the model; the gateway in between is real.
Owner 2026-12-03: APIs must not break, their contracts secured by tests. Extra fields in answers are allowed (ours:
tps, runtime_seconds, ...); the promised ones must stay, with their types."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import gateway

MODEL = "contract-model.gguf"


class Upstream(BaseHTTPRequestHandler):
    status = 200
    timings = None
    logprobs = None

    def log_message(self, *a):
        pass

    def _json(self, obj, status=200):
        out = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if Upstream.status != 200:
            return self._json({"error": {"code": Upstream.status, "message": "upstream says no"}}, Upstream.status)
        if self.path == "/v1/chat/completions" and body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("Hel", "lo"):
                chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                         "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            end = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
            return
        if self.path == "/v1/chat/completions":
            return self._json({"id": "c1", "object": "chat.completion", "created": 1, "model": "m",
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "Hello"},
                                            **({"logprobs": Upstream.logprobs} if Upstream.logprobs else {})}],
                               "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                               **({"timings": Upstream.timings} if Upstream.timings is not None else {})})
        if self.path == "/v1/embeddings":
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self._json({"object": "list", "model": "m", "usage": {"prompt_tokens": 2, "total_tokens": 2},
                               "data": [{"object": "embedding", "index": i, "embedding": [0.1, 0.2]}
                                        for i in range(len(inputs))]})
        if self.path == "/v1/rerank":
            return self._json({"model": "m", "usage": {"prompt_tokens": 5, "total_tokens": 5},
                               "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]})
        self._json({"error": "not here"}, 404)

    def do_GET(self):
        self._json({"status": "ok"})


@pytest.fixture
def gw(monkeypatch, tmp_path):
    Upstream.status = 200
    Upstream.timings = None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    model = tmp_path / MODEL
    model.write_bytes(b"GGUF")

    async def load(model_path=None, **kw):
        gateway.state.managed_processes[port] = {"model": str(model), "active_requests": 0, "last_used": 0,
                                                 "parallel": 1}
        return port

    async def no_plugin(name):
        return None
    monkeypatch.setattr(gateway, "get_or_load_model", load)
    monkeypatch.setattr(gateway, "resolve_model_path", lambda n: str(model))
    monkeypatch.setattr(gateway.llm_plugins, "find", no_plugin)
    monkeypatch.setattr(gateway, "reset_keep_alive", lambda *a: None)
    monkeypatch.setattr(gateway, "MODEL_DIRS", [str(tmp_path)])      # never this machine's model folders
    monkeypatch.setattr(gateway, "LORA_DIRS", [])
    yield TestClient(app, client=("127.0.0.1", 50000))
    gateway.state.managed_processes.pop(port, None)
    srv.shutdown()


CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5}


def test_chat_completion_shape(gw):
    r = gw.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "chat.completion" and isinstance(d["id"], str) and isinstance(d["created"], int)
    assert isinstance(d["model"], str)
    c = d["choices"][0]
    assert c["index"] == 0 and c["message"]["role"] == "assistant" and c["message"]["content"] == "Hello"
    assert c["finish_reason"] == "stop"
    assert all(isinstance(d["usage"][k], int) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))


def test_llama_cpps_own_timings_are_passed_on_when_it_sends_them(gw):
    """An extra of ours (2026-12-04, for ai-serve-benchmark): prompt and generation speed apart, as llama.cpp
    measured them -- `tps` is tokens over the whole request. Absent when the upstream sends none."""
    assert gw.post("/v1/chat/completions", json=CHAT).json().get("timings") is None
    Upstream.timings = {"prompt_n": 3, "prompt_per_second": 812.5, "predicted_n": 1, "predicted_per_second": 61.2}
    assert gw.post("/v1/chat/completions", json=CHAT).json()["timings"] == Upstream.timings
    Upstream.timings = "not an object"
    assert gw.post("/v1/chat/completions", json=CHAT).json().get("timings") is None


def test_logprobs_asked_for_are_passed_on(gw):
    """OpenAI's choices[].logprobs (2026-12-12: the gateway dropped them, so reading a decision from an LLM's option
    letters -- "LLM-as-Jev" -- couldn't go through it). As llama-server sends them; absent when it sends none."""
    assert "logprobs" not in gw.post("/v1/chat/completions", json=CHAT).json()["choices"][0] or \
        gw.post("/v1/chat/completions", json=CHAT).json()["choices"][0]["logprobs"] is None
    Upstream.logprobs = {"content": [{"token": "A", "logprob": -0.05,
                                      "top_logprobs": [{"token": "A", "logprob": -0.05}, {"token": "B", "logprob": -3.1}]}]}
    try:
        got = gw.post("/v1/chat/completions", json={**CHAT, "logprobs": True, "top_logprobs": 2}).json()
        assert got["choices"][0]["logprobs"] == Upstream.logprobs
    finally:
        Upstream.logprobs = None


def test_chat_stream_is_server_sent_events_ending_with_done(gw):
    with gw.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        lines = [l for l in r.iter_lines() if l.strip()]
    assert all(l.startswith("data: ") for l in lines) and lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[6:]) for l in lines[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks) == "Hello"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_unknown_request_fields_pass_through(gw, monkeypatch):
    """OpenAI sampling params and llama.cpp extensions the gateway doesn't know reach the model unchanged."""
    seen = {}
    orig = gateway._for_upstream

    def spy(payload, up):
        seen.update(payload)
        return orig(payload, up)
    monkeypatch.setattr(gateway, "_for_upstream", spy)
    gw.post("/v1/chat/completions", json={**CHAT, "top_k": 7, "dry_multiplier": 0.5, "logit_bias": {"1": -1}})
    assert seen["top_k"] == 7 and seen["dry_multiplier"] == 0.5 and seen["logit_bias"] == {"1": -1}


def test_embeddings_shape(gw):
    r = gw.post("/v1/embeddings", json={"model": MODEL, "input": ["a", "b"]})
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "list" and [e["index"] for e in d["data"]] == [0, 1]
    assert all(e["object"] == "embedding" and all(isinstance(x, float) for x in e["embedding"]) for e in d["data"])


def test_rerank_shape_with_documents(gw):
    r = gw.post("/v1/rerank", json={"model": MODEL, "query": "q", "documents": ["zero", "one"]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["index"] for x in res] == [1, 0] and all(isinstance(x["relevance_score"], float) for x in res)
    assert res[0]["document"] in ("one", {"text": "one"})          # the gateway fills the document back in


def test_model_list_shape(gw):
    d = gw.get("/v1/models").json()
    assert d["object"] == "list" and isinstance(d["data"], list) and d["data"]
    for m in d["data"]:
        assert isinstance(m["id"], str) and m["object"] == "model" and isinstance(m["owned_by"], str)


# --- errors -------------------------------------------------------------------------------------------------------

def test_an_error_is_detail(gw):
    """Every refusal: an HTTP status and {"detail": ...} -- a string for the gateway's own refusals, a list for a
    malformed request (422)."""
    r = gw.post("/v1/chat/completions", json={"messages": "x"})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)
    r = gw.post("/v1/chat/completions", json={**CHAT, "model": f"{MODEL}+Bad!"})
    assert r.status_code == 400 and isinstance(r.json()["detail"], str)


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_an_upstream_refusal_keeps_its_status(gw, status):
    Upstream.status = status
    r = gw.post("/v1/chat/completions", json={**CHAT, "retries": 0})
    assert r.status_code in (status, 502) and isinstance(r.json()["detail"], str)
    if status < 500:
        assert r.status_code == status


def test_a_streamed_upstream_refusal_is_a_status_not_a_200_stream(gw):
    Upstream.status = 400
    with gw.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}) as r:
        assert r.status_code == 400


def test_cancel_unknown_request_is_answered(gw):
    r = gw.post("/v1/chat/cancel", json={"request_id": "abcdefghijklmnop"})
    assert r.status_code in (200, 409)


# --- OpenAI's error object next to `detail` (owner 2026-12-03) -------------------------------------------------------
# OpenAI client libraries read body["error"]["message"]; ai-serve's own clients read `detail`. Both are there on /v1;
# /api keeps its own form.

def test_own_refusal_carries_openai_error(gw):
    d = gw.post("/v1/chat/completions", json={**CHAT, "model": f"{MODEL}+Bad!"}).json()
    assert isinstance(d["detail"], str)
    assert d["error"] == {"message": d["detail"], "type": "invalid_request_error", "param": None, "code": None}


def test_malformed_request_carries_openai_error(gw):
    d = gw.post("/v1/chat/completions", json={"messages": "x"}).json()
    assert isinstance(d["detail"], list)
    assert d["error"]["type"] == "invalid_request_error" and "model" in d["error"]["message"]
    assert "messages" in d["error"]["message"]


def test_server_side_errors_are_server_error(gw):
    Upstream.status = 500
    d = gw.post("/v1/chat/completions", json={**CHAT, "retries": 0}).json()
    assert d["error"]["type"] == "server_error" and d["error"]["message"] == d["detail"]


def test_the_error_types(gw):
    from backend.api_errors import error_object
    types = {s: error_object(s, "x")["type"] for s in (400, 401, 403, 404, 409, 422, 429, 499, 500, 502, 503, 504, 507)}
    assert types == {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                     404: "not_found_error", 409: "invalid_request_error", 422: "invalid_request_error",
                     429: "rate_limit_error", 499: "invalid_request_error", 500: "server_error", 502: "server_error",
                     503: "server_error", 504: "server_error", 507: "server_error"}


def test_other_surfaces_keep_their_form(gw):
    r = gw.get("/api/cluster/nodes/no-such-device")      # an /api refusal: only detail
    assert r.status_code == 404 and "detail" in r.json() and "error" not in r.json()
