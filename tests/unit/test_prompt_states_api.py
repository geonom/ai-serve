"""POST /v1/llm/prompt-states (owner 2026-12-12, an option): warm a model's fixed system prompt and keep it across a
restart. A fake llama-server stands in -- it reads prompts, saves and restores slot 0 into its --slot-save-path; the
gateway in between is real. Rules: tests/unit/test_prompt_states.py."""
import glob
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import gateway

MODEL = "chat-model.gguf"
SYSTEM = {"role": "system", "content": "You are the assistant ... (tools, rules)"}
WARM = {"model": MODEL, "name": "assistant-job", "messages": [SYSTEM, {"role": "user", "content": "."}]}


class Server(BaseHTTPRequestHandler):
    folder = ""
    slot = 0              # tokens held in slot 0
    sneak_in = 0          # tokens another request adds between the warming and the save
    requests = []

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
        Server.requests.append((self.path, body))
        if self.path == "/v1/chat/completions":
            total = 9000
            cached = min(Server.slot, total)
            Server.slot = total + 1
            return self._json({"choices": [{"message": {"content": "."}, "finish_reason": "length"}],
                               "timings": {"prompt_n": total - cached, "cache_n": cached}})
        if self.path == "/slots/0?action=save":
            Server.slot += Server.sneak_in
            with open(os.path.join(Server.folder, body["filename"]), "w") as f:
                f.write(str(Server.slot))
            return self._json({"id_slot": 0, "filename": body["filename"], "n_saved": Server.slot})
        if self.path == "/slots/0?action=restore":
            with open(os.path.join(Server.folder, body["filename"])) as f:
                Server.slot = int(f.read())
            return self._json({"id_slot": 0, "n_restored": Server.slot})
        self._json({"error": "not here"}, 404)


@pytest.fixture
def gw(monkeypatch, tmp_path):
    Server.folder, Server.slot, Server.sneak_in, Server.requests = str(tmp_path / "states"), 0, 0, []
    os.makedirs(Server.folder, mode=0o700)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    model = tmp_path / MODEL
    model.write_bytes(b"GGUF")

    async def load(model_path=None, **kw):
        gateway.state.managed_processes[port] = {"model": str(model), "active_requests": 0, "last_used": 0,
                                                 "parallel": 1, "prompt_state_dir": Server.folder}
        return port

    async def no_plugin(name):
        return None
    monkeypatch.setattr(gateway, "get_or_load_model", load)
    monkeypatch.setattr(gateway, "resolve_model_path", lambda n: str(model))
    monkeypatch.setattr(gateway.llm_plugins, "find", no_plugin)
    monkeypatch.setattr(gateway, "reset_keep_alive", lambda *a: None)
    monkeypatch.setattr(gateway, "MODEL_DIRS", [str(tmp_path)])
    monkeypatch.setattr(gateway, "LORA_DIRS", [])
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES", "on")
    yield TestClient(app, client=("127.0.0.1", 50000))
    gateway.state.managed_processes.pop(port, None)
    srv.shutdown()


def _states(name="assistant-job"):
    return sorted(glob.glob(os.path.join(Server.folder, name + "@*.bin")))


def test_the_first_warming_reads_and_saves(gw):
    r = gw.post("/v1/llm/prompt-states", json=WARM)
    assert r.status_code == 200, r.text
    assert r.json()["saved"] is True and r.json()["read_tokens"] == 9000 and r.json()["restored_tokens"] == 0
    assert len(_states()) == 1
    completion = next(b for p, b in Server.requests if p == "/v1/chat/completions")
    assert completion["max_tokens"] == 1 and completion["id_slot"] == 0 and completion["messages"] == WARM["messages"]


def test_after_a_restart_the_state_comes_back_and_little_is_read(gw):
    gw.post("/v1/llm/prompt-states", json=WARM)
    Server.slot, Server.requests = 0, []                            # the model server restarted: nothing cached
    r = gw.post("/v1/llm/prompt-states", json=WARM).json()
    assert r["restored_tokens"] == 9001 and r["read_tokens"] == 0 and r["saved"] is False
    assert [p for p, _ in Server.requests] == ["/slots/0?action=restore", "/v1/chat/completions"]


def test_a_request_that_came_in_between_is_never_kept(gw):
    # privacy: the slot held someone's conversation by the time it was saved -- the file is dropped again
    Server.sneak_in = 400
    r = gw.post("/v1/llm/prompt-states", json=WARM).json()
    assert r["saved"] is False and not os.listdir(Server.folder)


@pytest.mark.parametrize("change,status", [
    ({"name": "../etc/x"}, 400),
    ({"messages": [SYSTEM, {"role": "user", "content": "x" * 500}]}, 400),
    ({"messages": [SYSTEM, {"role": "assistant", "content": "a"}, {"role": "user", "content": "."}]}, 400),
])
def test_refused(gw, change, status):
    assert gw.post("/v1/llm/prompt-states", json={**WARM, **change}).status_code == status
    assert not Server.requests


def test_off_unless_switched_on(gw, monkeypatch):
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES", "off")
    r = gw.post("/v1/llm/prompt-states", json=WARM)
    assert r.status_code == 404 and "AI_SERVE_PROMPT_STATES" in r.json()["detail"]


def test_an_instance_started_before_switching_on_says_so(gw, monkeypatch):
    async def load(model_path=None, **kw):
        port = next(iter(gateway.state.managed_processes), None)
        gateway.state.managed_processes[port]["prompt_state_dir"] = None
        return port
    gw.post("/v1/llm/prompt-states", json=WARM)                    # starts the instance
    monkeypatch.setattr(gateway, "get_or_load_model", load)
    r = gw.post("/v1/llm/prompt-states", json=WARM)
    assert r.status_code == 409 and "unload" in r.json()["detail"]


def test_a_state_that_no_longer_fits_is_saved_again(gw):
    # the prompt changed since (a new tool): after the restore most of it had to be read again -- the new one is kept
    gw.post("/v1/llm/prompt-states", json=WARM)
    with open(_states()[0], "w") as f:
        f.write("100")                                              # an old state: only 100 tokens still match
    Server.slot = 0
    r = gw.post("/v1/llm/prompt-states", json=WARM).json()
    assert r["restored_tokens"] == 100 and r["read_tokens"] == 8900 and r["saved"] is True
    assert open(_states()[0]).read() == "9001"


def test_a_new_prompt_under_a_name_keeps_the_last_few_and_replaces_the_oldest(gw, monkeypatch):
    # owner 2026-12-12: the last few system prompts per name stay on the disk (switching tools back and forth)
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES_KEEP", "2")
    def warm(text):
        Server.slot = 0
        return gw.post("/v1/llm/prompt-states", json={**WARM, "messages": [
            {"role": "system", "content": text}, {"role": "user", "content": "."}]}).json()
    warm("tools A")
    first = _states()
    warm("tools B")
    assert len(_states()) == 2
    assert warm("tools A")["restored_tokens"] > 0                  # A back from the disk, now the most recently used
    warm("tools C")                                               # replaces B, the least recently used
    assert len(_states()) == 2 and first[0] in _states()
    assert warm("tools B")["restored_tokens"] == 0


def test_a_state_not_kept_replaces_nothing(gw, monkeypatch):
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES_KEEP", "1")
    gw.post("/v1/llm/prompt-states", json=WARM)
    before = _states()
    Server.slot, Server.sneak_in = 0, 400                         # someone's request came in between
    r = gw.post("/v1/llm/prompt-states", json={**WARM, "messages": [
        {"role": "system", "content": "another"}, {"role": "user", "content": "."}]}).json()
    assert r["saved"] is False and _states() == before
