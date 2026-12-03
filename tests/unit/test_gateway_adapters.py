"""Picking a LoRA adapter per request through the gateway (backend/llm_adapters.py, gateway._resolve_upstream):
`<model>+<adapter>` or the field `adapter` on /v1/chat/completions, /v1/messages, /v1/responses -> the request goes to
the local instance with llama-server's `lora` scales; only local models; bad names 400."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import gateway

MODEL = "Qwen3.8-27B-UD-Q4_K_XL.gguf"


class Fake(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        Fake.seen.append((self.path, json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))))
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": "ok"}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def local(monkeypatch, tmp_path):
    Fake.seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    model = tmp_path / MODEL
    model.write_bytes(b"GGUF")
    loads = []

    async def fake_load(model_path, adapter=None, **kw):
        loads.append((model_path, adapter))
        if adapter not in (None, "pi", "super"):
            raise gateway.HTTPException(status_code=400, detail=f"No adapter {adapter!r}")
        gateway.state.managed_processes[port] = {"model": str(model), "adapters": ["pi", "super"],
                                                 "active_requests": 0, "last_used": 0}
        return port

    async def no_plugin(name):
        return None
    monkeypatch.setattr(gateway, "get_or_load_model", fake_load)
    monkeypatch.setattr(gateway, "resolve_model_path", lambda n: str(tmp_path / n) if n else str(model))
    monkeypatch.setattr(gateway.llm_plugins, "find", no_plugin)
    monkeypatch.setattr(gateway, "reset_keep_alive", lambda *a: None)
    yield loads
    gateway.state.managed_processes.pop(port, None)
    srv.shutdown()


def post(path, body):
    return TestClient(app, client=("127.0.0.1", 50000)).post(path, json=body)


CHAT = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5}


def test_model_name_with_plus_picks_the_adapter(local):
    r = post("/v1/chat/completions", {**CHAT, "model": f"{MODEL}+super"})
    assert r.status_code == 200 and r.json()["model"] == f"{MODEL}+super"
    assert local[-1][1] == "super"
    assert Fake.seen[-1][1]["lora"] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]
    assert "adapter" not in Fake.seen[-1][1]


def test_adapter_field_does_the_same(local):
    post("/v1/chat/completions", {**CHAT, "model": MODEL, "adapter": "pi"})
    assert Fake.seen[-1][1]["lora"] == [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]
    assert "adapter" not in Fake.seen[-1][1]


def test_without_adapter_every_adapter_is_switched_off(local, monkeypatch):
    """llama.cpp b12818 applies an adapter at 1.0 to requests without `lora` despite --lora-init-without-apply."""
    async def fake_load(model_path, adapter=None, **kw):
        port = [p for p, i in gateway.state.managed_processes.items() if i.get("adapters")]
        return port[0] if port else await original(model_path, adapter=adapter, **kw)
    original = gateway.get_or_load_model
    post("/v1/chat/completions", {**CHAT, "model": f"{MODEL}+pi"})     # loads the instance with its adapters
    monkeypatch.setattr(gateway, "get_or_load_model", fake_load)
    post("/v1/chat/completions", {**CHAT, "model": MODEL})
    assert Fake.seen[-1][1]["lora"] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]


@pytest.mark.parametrize("path,body", [
    ("/v1/messages", {"model": f"{MODEL}+super", "max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]}),
    ("/v1/responses", {"model": MODEL, "adapter": "super", "input": "Hi"}),
])
def test_other_formats(local, path, body):
    assert post(path, body).status_code == 200
    sent = Fake.seen[-1]
    assert sent[0] == path and sent[1]["lora"][1] == {"id": 1, "scale": 1.0} and "adapter" not in sent[1]
    assert sent[1]["model"] == body["model"]           # what the caller sent goes on unchanged (llama-server ignores)


@pytest.mark.parametrize("body,status", [
    ({"model": f"{MODEL}+nope"}, 400),                  # no such adapter for this model
    ({"model": f"{MODEL}+Bad!"}, 400),                  # not a name
    ({"model": f"{MODEL}+pi", "adapter": "super"}, 400),   # two different ones
    ({"model": "missing.gguf+pi"}, 400),                # adapters only for models here
])
def test_refusals(local, body, status):
    assert post("/v1/chat/completions", {**CHAT, **body}).status_code == status


def test_plugin_models_get_no_adapter(local, monkeypatch):
    class P:
        name = "Strata"

    async def find(name):
        return (P, {"id": "strata"})
    monkeypatch.setattr(gateway.llm_plugins, "find", find)
    r = post("/v1/chat/completions", {**CHAT, "model": "strata+pi"})
    assert r.status_code == 400 and "plugin" in r.json()["detail"]
