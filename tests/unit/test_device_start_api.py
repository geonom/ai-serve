"""Starting a model by hand on an enrolled device (owner 2026-12-03: "angeben, auf welcher GPU bzw. auf welchem Gerät
ich die starten möchte"): /api/start with `device`, the running ones in /api/status `devices`, stopping with
DELETE /api/cluster/nodes/{node}/instances/{id}. Rules in backend/cluster/service.py (test_cluster_service.py)."""
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import cluster, dashboard


def client():
    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture
def cl(monkeypatch, tmp_path):
    f = tmp_path / "gemma.gguf"
    f.write_bytes(b"x" * (2 << 20))
    calls = []

    async def start_on(node, name, local_path, ctx_size, local_size_mb=None, mode="chat", pooling=None):
        calls.append(("start", node, name, local_path, ctx_size, local_size_mb))
        return {"state": "ready", "node": node, "instance": "i1", "model": name}

    async def stop_on(node, iid, force=False):
        calls.append(("stop", node, iid, force))

    async def instances():
        return [{"node": "Mac", "instance": "i1", "model": "gemma.gguf", "state": "ready", "ctx_size": 8192,
                 "started_by": "hand"}]
    monkeypatch.setattr(dashboard.CLUSTER, "start_on", start_on)
    monkeypatch.setattr(dashboard.CLUSTER, "stop_on", stop_on)
    monkeypatch.setattr(dashboard.CLUSTER, "device_instances", instances)
    monkeypatch.setattr(dashboard.CLUSTER, "has_nodes", lambda: True)

    class Rec:
        id = "Mac"
    monkeypatch.setattr(cluster, "_node", lambda i: Rec)
    return f, calls


def test_start_on_a_device_never_loads_here(cl, monkeypatch):
    f, calls = cl

    async def no(*a, **kw):
        raise AssertionError("started here")
    monkeypatch.setattr(dashboard, "reserve_free_port", no)
    r = client().post("/api/start", json={"model_path": str(f), "device": "Mac", "ctx_size": 8192})
    assert r.status_code == 200 and r.json()["status"] == "started" and r.json()["instance"] == "i1"
    assert calls == [("start", "Mac", "gemma.gguf", str(f), 8192, 2)]


def test_status_lists_device_instances(cl):
    d = client().get("/api/status").json()
    assert d["devices"][0]["node"] == "Mac" and d["devices"][0]["started_by"] == "hand"


def test_stop_on_a_device(cl):
    _, calls = cl
    r = client().delete("/api/cluster/nodes/Mac/instances/i1?force=true")
    assert r.status_code == 200 and calls[-1] == ("stop", "Mac", "i1", True)
