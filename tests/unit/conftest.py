import os

# Before anything imports backend.main: unit tests must not write into the live
# logs/backend.log (their deliberate bad requests look like real incidents there).
os.environ.setdefault("LLAMA_SERVE_LOG_TO_FILE", "0")
# Starlette's TestClient sends "Host: testserver" -- a name the Host check (backend/access/hosts.py) would refuse.
os.environ.setdefault("AI_SERVE_ALLOWED_HOSTS", "testserver")
# ... nor into the live model header cache (model_header_cache.json)
import tempfile as _tempfile
os.environ.setdefault("MODEL_HEADER_CACHE_FILE", os.path.join(_tempfile.mkdtemp(prefix="ai-serve-test-"), "headers.json"))

import pytest


@pytest.fixture(autouse=True)
def _shared_views_build_fresh(monkeypatch):
    """backend/shared_view.py: views serve a recent value in the gateway; tests swap their inputs (the registry, the
    process snapshot) mid-test, so here every read builds anew. test_shared_view.py switches it back."""
    from backend import shared_view
    monkeypatch.setattr(shared_view, "ALWAYS_FRESH", True)


@pytest.fixture(autouse=True)
def _plugins_unreachable(monkeypatch):
    """Unit tests never talk to (or start) a real plugin on this machine (tts-serve, stt-serve ...):
    every plugin call fails to connect and nothing is started. Tests that exercise a plugin install their own
    transport (registry._transport) or fakes on top."""
    import httpx

    from backend.plugins import registry

    def _down(request):
        raise httpx.ConnectError("plugins are unreachable in unit tests")

    async def _no_start(*a, **k):
        return False

    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(_down))
    monkeypatch.setattr(registry, "ensure_running", _no_start)
    # nor this machine's processes: whose a plugin's port is (registry.owner) is "nobody's" unless a test says
    monkeypatch.setattr(registry, "_observe_owner", lambda m: ("none", ""))
    from backend.plugins import external     # never this machine's own added model servers (model_servers.json)
    monkeypatch.setattr(external, "FILE", os.devnull + ".none")


@pytest.fixture(autouse=True)
def _llamacpp_versions_of_their_own(monkeypatch, tmp_path):
    """Never this machine's llama.cpp versions, choices or compatibility book (llamacpp_runtimes.json,
    llamacpp_compat.json), never its llama-server binaries, never GitHub: one version (the setting's, missing)
    unless a test builds its own service."""
    from backend import llamacpp_service as S

    def no_network():
        raise RuntimeError("no network in unit tests")
    svc = S.RuntimeService(str(tmp_path / "llamacpp_runtimes.json"), str(tmp_path / "llamacpp_compat.json"),
                           "/nonexistent-llama.cpp/build/bin/llama-server", str(tmp_path / "no-runtimes"),
                           suggest_glob=str(tmp_path / "no-suggestions*"), release_fetcher=no_network)
    monkeypatch.setattr(S, "RUNTIMES", svc)


@pytest.fixture(autouse=True)
def _no_cluster_devices(monkeypatch):
    """No enrolled devices unless a test says so -- otherwise a real node enrolled on
    this machine (cluster_nodes.json) would take requests in unrelated tests."""
    from backend.cluster import service
    monkeypatch.setattr(service.SERVICE, "has_nodes", lambda: False)


@pytest.fixture(autouse=True)
def _gpu_manager_never_touches_real_gpus(monkeypatch):
    """The real GPU manager measures this machine's GPUs and may unload real
    consumers (llama-servers, ComfyUI, TTS engines). Unit tests get one that grants
    every reservation and never unloads anything; tests of the manager itself build
    their own LocalGpuManager."""
    from backend.cluster import local
    from backend.cluster.consumers import Reservation

    async def reserve(gpu, need_mb, purpose):
        return Reservation(id="test", gpu=gpu, mb=need_mb, purpose=purpose, created=0), [], ""

    async def make_room(gpu, need_mb, purpose):
        return True, [], ""

    async def evict(*a, **kw):
        raise AssertionError("unit tests must not unload real GPU consumers")
    monkeypatch.setattr(local.MANAGER, "reserve", reserve)
    monkeypatch.setattr(local.MANAGER, "make_room", make_room)
    monkeypatch.setattr(local.MANAGER, "evict", evict)
    monkeypatch.setattr(local.MANAGER, "confirm", lambda rid, pid: True)

    async def reserve_exclusive(gpus, purpose):
        return [Reservation(id=f"x{g}", gpu=g, mb=0, purpose=purpose, created=0, exclusive=True) for g in gpus], [], ""

    async def raise_if_exclusive(gpu, purpose):
        return None
    monkeypatch.setattr(local.MANAGER, "reserve_exclusive", reserve_exclusive)

    async def snapshot():
        return [], [], {}
    monkeypatch.setattr(local.MANAGER, "snapshot", snapshot)
    monkeypatch.setattr(local.MANAGER, "raise_if_exclusive", raise_if_exclusive)




@pytest.fixture(autouse=True)
def _no_gpu_uuids(monkeypatch):
    """GPUs have numbers only, unless a test gives them UUIDs (backend/gpu_ids.py would ask this machine's
    nvidia-smi)."""
    from backend import gpu_ids
    monkeypatch.setattr(gpu_ids, "table", lambda: {})


@pytest.fixture(autouse=True)
def _no_name_lookups(monkeypatch):
    """Test servers built on http.server call socket.getfqdn() while binding -- ~35 s each on a Mac CI runner whose
    name resolution hangs. Nothing in the tests needs the answer."""
    import socket
    monkeypatch.setattr(socket, "getfqdn", lambda name="": name or "localhost")


@pytest.fixture(autouse=True)
def _no_network_name_lookup(monkeypatch):
    """The Host check asks the network provider for this machine's name (`tailscale status`) -- not in unit tests."""
    from backend.access import hosts
    monkeypatch.setattr(hosts, "_network_hostname", lambda: "")
    hosts._cache.clear()
