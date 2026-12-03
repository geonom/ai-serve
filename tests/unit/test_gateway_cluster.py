"""Gateway -> device fallback (backend/routers/gateway.py::_resolve_upstream).

Local first, as before. A device is used only when this machine can't serve the
model: 507 (no VRAM anywhere / Strata owns the GPUs) or the file isn't here --
and only when devices are enrolled. An explicit gpu_id that doesn't fit (400)
stays a 400. If no device helps either, the caller sees both reasons."""
import asyncio

import pytest
from fastapi import HTTPException

from backend.cluster.service import Upstream
from backend.routers import gateway


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x" * (3 << 20))
    monkeypatch.setattr(gateway, "resolve_model_path", lambda name: str(f))
    return f


def devices(monkeypatch, on=True, result=None, error=None):
    calls = []

    async def upstream_for(name, local_path, ctx_size, keep_alive, local_size_mb=None, mode="chat", pooling=None):
        calls.append((name, local_path, local_size_mb))
        if error:
            raise error
        return result or Upstream(kind="node", base="http://100.1.1.1:8040/v1/instances/i/proxy", label="m @ mac")
    monkeypatch.setattr(gateway.CLUSTER, "has_nodes", lambda: on)
    monkeypatch.setattr(gateway.CLUSTER, "upstream_for", upstream_for)
    return calls


def failing_local(monkeypatch, status, detail="Insufficient VRAM on all GPUs"):
    async def load(**kw):
        raise HTTPException(status_code=status, detail=detail)
    monkeypatch.setattr(gateway, "get_or_load_model", load)


def resolve():
    return asyncio.run(gateway._resolve_upstream("m.gguf", ctx_size=8192, keep_alive=300))


def test_507_goes_to_device(local_model, monkeypatch):
    failing_local(monkeypatch, 507)
    calls = devices(monkeypatch)
    up = resolve()
    assert up.kind == "node" and calls == [("m.gguf", str(local_model), 3)]


def test_400_explicit_gpu_stays(local_model, monkeypatch):
    failing_local(monkeypatch, 400, "Not enough VRAM on GPU 1")
    calls = devices(monkeypatch)
    with pytest.raises(HTTPException) as e:
        resolve()
    assert e.value.status_code == 400 and calls == []


def test_no_devices_keeps_507(local_model, monkeypatch):
    failing_local(monkeypatch, 507)
    devices(monkeypatch, on=False)
    with pytest.raises(HTTPException) as e:
        resolve()
    assert e.value.status_code == 507


def test_missing_file_goes_to_device_without_local_load(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "resolve_model_path", lambda name: str(tmp_path / "nowhere.gguf"))

    async def load(**kw):
        raise AssertionError("must not try a local load for a file that isn't here")
    monkeypatch.setattr(gateway, "get_or_load_model", load)
    calls = devices(monkeypatch)
    assert resolve().kind == "node" and calls == [("nowhere.gguf", None, None)]


def test_both_reasons_when_nothing_helps(local_model, monkeypatch):
    failing_local(monkeypatch, 507, "Insufficient VRAM on all GPUs")
    devices(monkeypatch, error=HTTPException(status_code=507, detail="no device has room"))
    with pytest.raises(HTTPException) as e:
        resolve()
    assert "Insufficient VRAM" in e.value.detail and "no device has room" in e.value.detail


def test_copying_503_passes_through(local_model, monkeypatch):
    failing_local(monkeypatch, 507)
    devices(monkeypatch, error=HTTPException(status_code=503, detail="being copied", headers={"Retry-After": "120"}))
    with pytest.raises(HTTPException) as e:
        resolve()
    assert e.value.status_code == 503 and e.value.headers["Retry-After"] == "120"


def test_mode_derived_from_load_flags(local_model, monkeypatch):
    failing_local(monkeypatch, 507)
    seen = {}

    async def upstream_for(name, local_path, ctx_size, keep_alive, local_size_mb=None, mode="chat", pooling=None):
        seen.update(mode=mode, pooling=pooling)
        return Upstream(kind="node", base="http://x/v1/instances/i/proxy", label="m @ mac")
    monkeypatch.setattr(gateway.CLUSTER, "has_nodes", lambda: True)
    monkeypatch.setattr(gateway.CLUSTER, "upstream_for", upstream_for)
    asyncio.run(gateway._resolve_upstream("m.gguf", ctx_size=8192, keep_alive=300, embedding=True))
    assert seen == {"mode": "embedding", "pooling": None}
    asyncio.run(gateway._resolve_upstream("m.gguf", ctx_size=8192, keep_alive=300,
                                          embedding=True, reranking=True, pooling="rank"))
    assert seen == {"mode": "reranking", "pooling": "rank"}


def test_embeddings_endpoint_uses_device(local_model, monkeypatch):
    """/v1/embeddings goes through the same fallback and the device's proxy."""
    import httpx
    from fastapi.testclient import TestClient
    from backend.main import app
    failing_local(monkeypatch, 507)
    devices(monkeypatch, result=Upstream(kind="node", base="http://node.test/v1/instances/i/proxy",
                                         headers={"Authorization": "Bearer tok"}, label="m @ mac"))
    calls = []

    def handler(request):
        calls.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json={"object": "list", "model": "m", "data": [
            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 1, "total_tokens": 1}})
    real = httpx.AsyncClient
    monkeypatch.setattr(gateway.httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(handler), **kw))
    r = TestClient(app, client=("127.0.0.1", 50000)).post("/v1/embeddings", json={"model": "m.gguf", "input": "hi"})
    assert r.status_code == 200, r.text
    assert calls == [("http://node.test/v1/instances/i/proxy/v1/embeddings", "Bearer tok")]


def test_a_file_on_an_unmounted_drive_says_so_when_no_device_has_it(tmp_path, monkeypatch):
    # 2026-10-24: the device fallback's "not on this machine and on no device" hid the real reason
    link = tmp_path / "m.gguf"
    link.symlink_to(tmp_path / "unplugged" / "m.gguf")
    monkeypatch.setattr(gateway, "resolve_model_path", lambda name: str(link))
    devices(monkeypatch, error=HTTPException(status_code=400, detail="m.gguf: on no machine -- not here and on no device"))
    with pytest.raises(HTTPException) as e:
        resolve()
    assert e.value.status_code == 400
    assert "symlink" in e.value.detail and "mounted" in e.value.detail and "no device" in e.value.detail


# --- one device by name (owner 2026-12-03): `<model>@<device>` or `device` -> that device only, never here ---------

class _Rec:
    def __init__(self, i):
        self.id = i


@pytest.fixture
def mac(monkeypatch):
    from backend.routers import cluster
    monkeypatch.setattr(cluster.REGISTRY, "all", lambda: [_Rec("Mac")])
    calls = []

    async def upstream_for(name, local_path, ctx_size, keep_alive, local_size_mb=None, mode="chat", pooling=None,
                           only_node=None):
        calls.append((name, only_node))
        return Upstream(kind="node", base="http://100.1.1.1:8040/v1/instances/i/proxy", label=f"{name} @ {only_node}")
    monkeypatch.setattr(gateway.CLUSTER, "has_nodes", lambda: True)
    monkeypatch.setattr(gateway.CLUSTER, "upstream_for", upstream_for)

    async def no_local(**kw):
        raise AssertionError("loaded here")
    monkeypatch.setattr(gateway, "get_or_load_model", no_local)
    return calls


@pytest.mark.parametrize("model,device", [("m.gguf@Mac", None), ("m.gguf@mac", None), ("m.gguf", "mac")])
def test_named_device_only(local_model, mac, model, device):
    up = asyncio.run(gateway._resolve_upstream(model, device=device, ctx_size=8192, keep_alive=300))
    assert up.kind == "node" and mac == [("m.gguf", "Mac")]


def test_unknown_suffix_is_part_of_the_name(local_model, mac, monkeypatch):
    assert gateway._split_device("user@example.gguf", None) == ("user@example.gguf", None)


@pytest.mark.parametrize("model,device", [("m.gguf", "laptop"), ("m.gguf@Mac+super", None), ("default@Mac", None)])
def test_device_refusals(local_model, mac, model, device):
    with pytest.raises(HTTPException) as e:
        asyncio.run(gateway._resolve_upstream(model, device=device, ctx_size=8192, keep_alive=300))
    assert e.value.status_code == 400


def test_a_model_started_by_hand_on_a_device_gets_the_requests(local_model, monkeypatch):
    devices(monkeypatch)
    hand = Upstream(kind="node", base="http://100.1.1.1:8040/v1/instances/h/proxy", label="m.gguf @ Mac")

    async def manual(path, keep_alive):
        return hand
    monkeypatch.setattr(gateway.CLUSTER, "manual_upstream", manual)

    async def no_local(**kw):
        raise AssertionError("loaded here")
    monkeypatch.setattr(gateway, "get_or_load_model", no_local)
    assert resolve() is hand
