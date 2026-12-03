"""Contract coordinator <-> node agent (docs/contracts/agent.md): the current coordinator code against the real file
of every released agent (tests/fixtures/agents/agent_<version>.py, frozen copies) and the current one.

Owner 2026-12-03: each device's owner decides when its agent is updated, so a new coordinator meets old agents (and
an old coordinator new ones). Every agent here runs as a real HTTP server with a fake llama-server; the coordinator
side is the code the gateway really uses (ClusterService, the version overview, agent_call)."""
import asyncio
import glob
import importlib.util
import json
import os
import sys
import threading

import httpx
import pytest

from backend.cluster import service as service_mod
from backend.cluster.client import NodeUnreachable, agent_call
from backend.cluster.enrollment import NodeRecord
from backend.routers import versions as versions_router
from tests.unit.test_node_agent import FAKE_LLAMA_SERVER

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(os.path.dirname(HERE))
AGENTS = sorted(glob.glob(os.path.join(ROOT, "tests", "fixtures", "agents", "agent_*.py"))) + \
    [os.path.join(ROOT, "node_agent", "llama_serve_node.py")]
TOKEN = "c" * 40
CPU = [{"index": 0, "kind": "cpu", "name": "cpu", "total_mb": 8000, "free_mb": 4000}]


def _load(path):
    name = "contract_" + os.path.basename(path)[:-3].replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _label(path):
    return "current" if "node_agent" in path else os.path.basename(path)[6:-3].replace("_", ".")


@pytest.fixture(params=AGENTS, ids=_label)
def agent(request, tmp_path, monkeypatch):
    mod = _load(request.param)
    monkeypatch.setattr(mod, "detect_accelerators", lambda: [dict(a) for a in CPU])
    models = tmp_path / "models"
    models.mkdir()
    (models / "tiny.gguf").write_bytes(b"GGUF" + b"\0" * 100)
    binary = tmp_path / "bin" / "llama-server"
    binary.parent.mkdir()
    binary.write_text(FAKE_LLAMA_SERVER.replace("PYTHON", sys.executable))
    binary.chmod(0o755)
    cfg = {"node_name": "dev", "listen": "127.0.0.1", "port": 0, "token": TOKEN,
           "coordinator_login": "owner@github", "llama_server": str(binary), "model_dirs": [str(models)],
           "log_dir": str(tmp_path / "logs"), "data_dir": str(tmp_path / "data")}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    os.chmod(path, 0o600)
    server = mod.make_server(mod.AgentConfig.from_dict(cfg), str(path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rec = NodeRecord(id="dev", url=f"http://127.0.0.1:{server.server_address[1]}", token=TOKEN, enrolled_at=0)
    yield mod, rec
    mod.stop_all(server.agent)
    server.shutdown()


def run(coro):
    return asyncio.run(coro)


# --- what the agent promises (protocol 1) ------------------------------------------------------------------------------

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def check_node(n):
    for k in ("agent_version", "platform", "machine"):
        assert isinstance(n[k], str), k
    f = n["facts"]
    assert isinstance(f["platform"], str) and isinstance(f["machine"], str) and isinstance(f["gpu_vendors"], list)
    assert f["cuda_driver"] is None or (isinstance(f["cuda_driver"], list) and len(f["cuda_driver"]) == 2)
    assert isinstance(f["rocm"], bool) and isinstance(f["vulkan"], bool)
    assert n["accelerators"], "a device without accelerators is useless to the coordinator"
    for a in n["accelerators"]:
        assert _is_int(a["index"]) and a["kind"] in ("metal", "cuda", "rocm", "vulkan", "cpu")
        assert isinstance(a["name"], str) and _is_int(a["total_mb"]) and (a["free_mb"] is None or _is_int(a["free_mb"]))
    assert isinstance(n["runtime"], dict) and (n["runtime"]["llama_server"] is None or isinstance(n["runtime"]["llama_server"], str))
    assert isinstance(n["runtime_kinds"], list) and isinstance(n["instances"], list)
    if "runtime_updates" in n:
        assert n["runtime_updates"] in ("off", "ask", "on")
    if "agent_sha256" in n and n["agent_sha256"] is not None:
        assert len(n["agent_sha256"]) == 64


def check_instance(i):
    assert isinstance(i["id"], str) and isinstance(i["model"], str) and isinstance(i["state"], str)
    assert _is_int(i["ctx_size"]) and (i["gpu"] is None or _is_int(i["gpu"]))
    assert i.get("mode") in (None, "chat", "embedding", "reranking")


def test_node_answer(agent):
    _, rec = agent
    check_node(run(agent_call(rec, "GET", "/v1/node")))


def test_models_answer(agent):
    _, rec = agent
    models = run(agent_call(rec, "GET", "/v1/models"))["models"]
    assert [m["name"] for m in models] == ["tiny.gguf"] and all(_is_int(m["size_mb"]) for m in models)


def test_runtimes_and_downloads_answers(agent):
    _, rec = agent
    rt = run(agent_call(rec, "GET", "/v1/runtimes"))
    assert "active" in rt and isinstance(rt["install"]["state"], str)
    dl = run(agent_call(rec, "GET", "/v1/downloads"))
    assert isinstance(dl["downloads"], dict) and isinstance(dl["files"], list)


def test_budgets_as_the_coordinator_sends_them(agent):
    _, rec = agent
    assert run(agent_call(rec, "PUT", "/v1/budgets", {"0": 2000}))["budget_mb"] == {"0": 2000}


def test_errors_have_the_promised_form(agent):
    _, rec = agent
    r = httpx.get(rec.url + "/v1/node", headers={"Authorization": "Bearer wrong" + "x" * 40})
    assert r.status_code == 401 and isinstance(r.json()["error"], str)
    h = {"Authorization": f"Bearer {TOKEN}"}
    r = httpx.get(rec.url + "/v1/nothing", headers=h)
    assert r.status_code == 404 and isinstance(r.json()["error"], str)
    r = httpx.get(rec.url + "/v1/instances/nope", headers=h)
    assert r.status_code == 404
    r = httpx.post(rec.url + "/v1/instances", headers=h, json={"model": "../etc/passwd", "ctx_size": 4096, "gpu": 0})
    assert 400 <= r.status_code < 500 and isinstance(r.json()["error"], str)
    r = httpx.post(rec.url + "/v1/runtimes", headers=h, json={"tag": "nope"})
    assert 400 <= r.status_code < 500 and isinstance(r.json()["error"], str)


# --- the coordinator's own code against each agent ---------------------------------------------------------------------

@pytest.fixture
def coordinator(agent, monkeypatch):
    mod, rec = agent

    class Reg:
        def all(self):
            return [rec]

        def get(self, i):
            return rec if i == rec.id else None
    monkeypatch.setattr(service_mod, "registry", lambda: Reg())
    return service_mod.ClusterService(snapshot_ttl_s=0), rec


def test_probe_sees_the_device(coordinator):
    svc, rec = coordinator
    snap = run(svc._probe(rec))
    assert snap.online and snap.accelerators and snap.models == {"tiny.gguf": 0}


def test_start_request_proxy_and_stop_by_hand(coordinator):
    """The whole path a model on a device takes: start (the coordinator's chat start body: model, ctx_size, gpu --
    nothing an agent 0.1.0 would refuse), a request through the proxy, the instance listed, stopped."""
    svc, rec = coordinator

    async def scenario():
        out = await svc.start_on("dev", "tiny.gguf", None, 4096)
        assert out["state"] == "ready"
        inst = await agent_call(rec, "GET", f"/v1/instances/{out['instance']}")
        check_instance(inst)
        up = await svc.manual_upstream("tiny.gguf", 300)
        async with httpx.AsyncClient() as c:
            r = await c.post(up.url("/v1/chat/completions"), headers=up.headers,
                             json={"messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "echo hi"
            assert (await c.get(up.url("/slots"), headers=up.headers)).status_code == 403
        rows = await svc.device_instances()
        assert rows[0]["model"] == "tiny.gguf" and rows[0]["state"] == "ready"
        await svc.stop_on("dev", out["instance"])
        listed = (await agent_call(rec, "GET", "/v1/node"))["instances"]
        assert all(i["id"] != out["instance"] or i["state"] != "ready" for i in listed)
    run(scenario())


def test_gateway_fallback_start(coordinator):
    """upstream_for: the gateway's own start when this machine has no room."""
    svc, rec = coordinator
    up = run(svc.upstream_for("tiny.gguf", None, ctx_size=4096, keep_alive=300))
    assert up.kind == "node" and up.label == "tiny.gguf @ dev"


def test_version_overview_reads_every_agent(agent):
    _, rec = agent
    d = run(versions_router._device(rec))
    assert d["online"] and isinstance(d["agent_version"], str) and d["runtime"]


def test_an_unreachable_agent_is_offline_not_an_error(monkeypatch):
    rec = NodeRecord(id="gone", url="http://127.0.0.1:9", token=TOKEN, enrolled_at=0)
    with pytest.raises(NodeUnreachable):
        run(agent_call(rec, "GET", "/v1/node", timeout=1.0))
    assert run(versions_router._device(rec)) == {"id": "gone", "online": False}


def test_every_release_is_frozen_here():
    """Rule 5. And a released version is never changed: if the current agent's VERSION has a frozen copy, the file
    must be that copy -- edit the agent and you raise its version (two different files both called "0.1.0", one in
    the repo and one on the Mac, were how this started, 2026-12-03)."""
    import re
    versions = {os.path.basename(p)[6:-3].replace("_", ".") for p in AGENTS[:-1]}
    assert {"0.1.0", "0.2.0", "0.2.1"} <= versions
    with open(AGENTS[-1], "rb") as f:
        current = f.read()
    v = re.search(rb'^VERSION = "([^"]+)"', current, re.M).group(1).decode()
    frozen = os.path.join(ROOT, "tests", "fixtures", "agents", f"agent_{v.replace('.', '_')}.py")
    if os.path.exists(frozen):
        with open(frozen, "rb") as f:
            assert f.read() == current, f"node agent {v} is released and frozen -- raise VERSION for any change"


# --- what the coordinator sends, parsed by each agent's own request rules ------------------------------------------

def test_every_agent_accepts_the_coordinators_requests(agent):
    """Rule 3: the start, runtime and download requests built by today's coordinator code are valid for every
    released agent (the agents' own parsers, not a copy of their rules)."""
    from backend.cluster.models import HfRef, plan_model
    from backend.cluster.runtimes import Asset, RuntimeSpec
    from backend.routers.cluster import install_body
    mod, _ = agent
    metal = [{"index": 0, "kind": "metal", "name": "M5", "total_mb": 24576, "free_mb": None}]
    for body, accels in (({"model": "tiny.gguf", "ctx_size": 4096, "gpu": 0}, metal),   # chat: no mode, 0.1.0-safe
                         ({"model": "tiny.gguf", "ctx_size": 4096, "gpu": None}, CPU),  # CPU-only device: gpu null
                         ({"model": "tiny.gguf", "ctx_size": 4096, "gpu": 0, "mode": "embedding", "pooling": "cls"},
                          metal)):
        mod.StartRequest.from_dict(body, [dict(a) for a in accels])
    name = "llama-b12963-bin-macos-arm64.tar.gz"
    spec = RuntimeSpec(tag="b12963", variant="metal", files=(Asset(
        name=name, url=f"https://github.com/ggml-org/llama.cpp/releases/download/b12963/{name}", sha256="a" * 64,
        size=17063983, os="macos", variant="metal", arch="arm64", cudart=False),))
    mod.InstallRequest.from_dict(install_body(spec))
    coord = "http://100.64.0.1:8030"
    local = plan_model(coord, ("tiny.gguf", 104, "b" * 64), None, None)
    mod.DownloadRequest.from_dict(local, coord)
    hf = plan_model(coord, None, HfRef.parse("org/repo", "m-Q4_K_M.gguf", None), (123456, "c" * 64))
    mod.DownloadRequest.from_dict(hf, coord)


def test_the_coordinator_tolerates_a_future_agent(monkeypatch):
    """Rule 2: unknown fields are ignored, an unknown instance state is "not usable", an unknown install state is
    shown as it is -- nothing breaks when a newer agent answers."""
    from backend import versions as V
    rec = NodeRecord(id="dev", url="http://127.0.0.1:1", token=TOKEN, enrolled_at=0)
    node = {"agent_version": "9.0.0", "protocol": 1, "platform": "darwin", "machine": "arm64", "something_new": {"x": 1},
            "facts": {"platform": "darwin", "machine": "arm64", "gpu_vendors": [], "cuda_driver": None, "rocm": False,
                      "vulkan": False, "npu": True},
            "accelerators": [{"index": 0, "kind": "metal", "name": "M9", "total_mb": 64000, "free_mb": None,
                              "budget_mb": 32000, "bandwidth_gbs": 800}],
            "runtime": {"llama_server": "version: 2.0.0 (build 20000, commit x)", "flavour": "metal"},
            "runtime_kinds": ["metal"], "runtime_updates": "ask",
            "instances": [{"id": "s1", "model": "tiny.gguf", "state": "sleeping", "ctx_size": 4096, "gpu": 0}]}

    async def fake(r, method, path, body=None, timeout=10.0):
        if path == "/v1/node":
            return node
        if path == "/v1/models":
            return {"models": [{"name": "tiny.gguf", "size_mb": 1, "quant": "Q4"}], "more": True}
        if path == "/v1/instances" and method == "POST":
            return {"id": "n1", "model": body["model"], "state": "ready", "ctx_size": 4096, "gpu": 0, "x": 1}
        raise AssertionError(path)

    class Reg:
        def all(self):
            return [rec]

        def get(self, i):
            return rec
    monkeypatch.setattr(service_mod, "registry", lambda: Reg())
    monkeypatch.setattr(service_mod, "agent_call", fake)
    monkeypatch.setattr(versions_router, "agent_call", fake)
    svc = service_mod.ClusterService(snapshot_ttl_s=0)
    up = run(svc.upstream_for("tiny.gguf", None, ctx_size=4096, keep_alive=300))
    assert up.base.endswith("/v1/instances/n1/proxy")          # the "sleeping" one was not used
    d = run(versions_router._device(rec))
    rows = V.assess({"build": 12818, "agent_version": "0.2.1", "agent_sha256": "a" * 64}, [], [d])["items"]
    assert {r["kind"]: r["status"] for r in rows} == {"agent": "differs", "runtime": "differs"}
