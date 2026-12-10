"""Agents pause; a model must not shrink under them (owner 2026-12-10: "keep_alive-Problem danach auch beheben").

Found running Hermes Agent: one load asked keep_alive 43200, every later request (no keep_alive) set it back to 300,
the model was unloaded after five idle minutes, and the next request loaded it again with the default 32000 context
instead of the 65536 it had -- the agent's history no longer fit. Now: a request without keep_alive leaves a longer
time standing, and a reload without ctx_size takes the context this model last ran with."""
from backend import model_manager as mm


def test_a_request_without_keep_alive_does_not_shorten_it():
    assert mm.effective_keep_alive(None, 43200) == 43200
    assert mm.effective_keep_alive(None, None) == mm.DEFAULT_KEEP_ALIVE_S
    assert mm.effective_keep_alive(None, 60) == mm.DEFAULT_KEEP_ALIVE_S      # the default is the floor
    assert mm.effective_keep_alive(120, 43200) == 120                        # named: exactly what it says


def test_reset_keep_alive_keeps_the_longer_time(monkeypatch):
    monkeypatch.setattr(mm.asyncio, "create_task", lambda coro: (coro.close(), None)[1])
    monkeypatch.setattr(mm.state, "managed_processes", {7001: {"model": "/m/q.gguf", "keep_alive": 43200}})
    mm.reset_keep_alive(7001, None)
    assert mm.state.managed_processes[7001]["keep_alive"] == 43200
    mm.reset_keep_alive(7001, 90)
    assert mm.state.managed_processes[7001]["keep_alive"] == 90


def test_a_reload_without_ctx_size_takes_the_last_context(monkeypatch):
    monkeypatch.setattr(mm, "_last_ctx", {})
    assert mm.reload_ctx("/m/q.gguf", None) == mm.DEFAULT_CTX_SIZE
    mm.remember_ctx("/m/q.gguf", 65536)
    assert mm.reload_ctx("/m/q.gguf", None) == 65536
    assert mm.reload_ctx("/m/q.gguf", 8192) == 8192                          # asked for: that
    assert mm.reload_ctx("/m/other.gguf", None) == mm.DEFAULT_CTX_SIZE
