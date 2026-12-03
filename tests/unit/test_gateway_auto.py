"""The gateway's 'Auto' when every running chat model is busy (2026-12-03: the Playground's Auto chats waited
minutes behind a benchmark on AREX-2's one slot): it loads the default model (another GPU, its own instance); only
when there's no room (507) does the request queue behind the busy model, as before. Rules in
model_manager.auto_chat_paths (tests test_default_chat_model.py)."""
import asyncio

import pytest
from fastapi import HTTPException

from backend.routers import gateway
from backend.state import state


FULL = set()        # model paths whose load answers 507


@pytest.fixture
def setup(monkeypatch):
    loads = []
    ports = {"/m/gemma.gguf": 41001, "/m/AREX-2.gguf": 41002}

    async def fake_load(model_path, **kw):
        loads.append(model_path)
        if model_path in FULL:
            raise HTTPException(status_code=507, detail="no room")
        state.managed_processes[ports[model_path]] = {"model": model_path, "active_requests": 0}
        return ports[model_path]

    async def no_plugin(name):
        return None
    FULL.clear()
    monkeypatch.setattr(gateway, "get_or_load_model", fake_load)
    monkeypatch.setattr(gateway.llm_plugins, "find", no_plugin)
    monkeypatch.setattr(gateway, "auto_chat_paths", lambda: ("/m/gemma.gguf", "/m/AREX-2.gguf"))
    monkeypatch.setattr(gateway.os.path, "isfile", lambda p: True)
    yield loads
    for p in ports.values():
        state.managed_processes.pop(p, None)


def test_busy_auto_loads_the_default(setup):
    up = asyncio.run(gateway._resolve_upstream("default"))
    assert up.port == 41001 and setup == ["/m/gemma.gguf"]


def test_no_room_for_the_default_queues_behind_the_busy_one(setup):
    FULL.add("/m/gemma.gguf")
    up = asyncio.run(gateway._resolve_upstream(None))
    assert up.port == 41002 and setup == ["/m/gemma.gguf", "/m/AREX-2.gguf"]


def test_a_named_model_never_falls_back(setup, monkeypatch):
    monkeypatch.setattr(gateway, "resolve_model_path", lambda n: n)
    FULL.add("/m/gemma.gguf")
    with pytest.raises(HTTPException):
        asyncio.run(gateway._resolve_upstream("/m/gemma.gguf"))
    assert setup == ["/m/gemma.gguf"]
