"""What is out of date (backend/versions.py, pure) -- owner 2026-12-03: three times in one day an old part kept
running unnoticed (a device agent replaced but not restarted, a device on an old llama.cpp, this machine's build
pinned in a setting). The overview compares every part with this machine:
- device agent: by the sha256 of its running code (agents from 0.2.1 report it) -- version numbers lied ("0.1.0" in
  the repo and on the Mac were different files); an agent without a hash is judged by its version, and the same
  version without a hash is "unknown", never "ok";
- llama.cpp on devices and in running servers (also adopted foreign ones, e.g. a Homebrew build): its build number
  against this machine's; older = outdated, newer = differs (both flagged, older counts as outdated);
- offline devices and unknown builds are shown, not counted."""
from backend import versions as V

COORD = {"backend_version": 27, "build": 12818, "agent_version": "0.2.1", "agent_sha256": "a" * 64}


def items(**kw):
    out = V.assess(COORD, kw.get("instances", []), kw.get("devices", []))
    return out, {(i["kind"], i["where"]): i for i in out["items"]}


class TestBuildNumbers:
    def test_forms(self):
        assert V.build_of("b12818-a38695013") == 12818
        assert V.build_of("version: 1.1.0-dev (build 12963, commit debcc4d99)") == 12963
        assert V.build_of("version: 9670 (abc)") == 9670
        assert V.build_of("") is None and V.build_of(None) is None


class TestInstances:
    def test_same_build_ok(self):
        out, it = items(instances=[{"port": 1, "model": "m.gguf", "build_info": "b12818-a3", "origin": "gateway"}])
        assert it[("server", "port 1")]["status"] == "ok" and out["outdated"] == 0

    def test_an_adopted_older_server_is_flagged(self):
        out, it = items(instances=[{"port": 2, "model": "m.gguf", "build_info": "b9670-xx", "origin": "adopted"}])
        row = it[("server", "port 2")]
        assert row["status"] == "outdated" and "9670" in row["have"] and "adopted" in row["note"]
        assert out["outdated"] == 1

    def test_a_server_on_another_listed_version_by_choice_is_no_alarm(self):
        """Several llama.cpp versions (owner 2026-12-10): a model runs on b13004 because the default can't run it,
        or on b12010 because the owner chose it -- that is meant, not outdated."""
        out, it = items(instances=[{"port": 4, "model": "q.gguf", "build_info": "b12010-x", "origin": "gateway",
                                    "runtime": "llama.cpp-b12010", "runtime_reason": "pinned", "default": False}])
        row = it[("server", "port 4")]
        assert row["status"] == "ok" and "b12010" in row["have"] and "chosen" in row["note"]
        assert out["outdated"] == 0 and out["differs"] == 0

    def test_a_server_on_the_default_version_is_still_compared(self):
        out, it = items(instances=[{"port": 5, "model": "q.gguf", "build_info": "b12010-x", "origin": "gateway",
                                    "runtime": "llama.cpp-b12818", "runtime_reason": "default", "default": True}])
        assert it[("server", "port 5")]["status"] == "outdated"

    def test_unknown_build(self):
        out, it = items(instances=[{"port": 3, "model": "m.gguf", "build_info": None}])
        assert it[("server", "port 3")]["status"] == "unknown" and out["outdated"] == 0


def dev(**kw):
    return {"id": "Mac", "online": True, "agent_version": "0.2.1", "agent_sha256": "a" * 64,
            "runtime": "version: 1.1.0-dev (build 12818, commit x)", "runtime_updates": "ask", **kw}


class TestDevices:
    def test_all_current(self):
        out, it = items(devices=[dev()])
        assert it[("agent", "Mac")]["status"] == "ok" and it[("runtime", "Mac")]["status"] == "ok"
        assert out["outdated"] == 0

    def test_agent_with_another_hash_is_outdated_even_with_the_same_version(self):
        out, it = items(devices=[dev(agent_sha256="b" * 64)])
        assert it[("agent", "Mac")]["status"] == "outdated" and out["outdated"] == 1

    def test_old_agent_without_hash_is_judged_by_version(self):
        _, it = items(devices=[dev(agent_version="0.1.0", agent_sha256=None)])
        assert it[("agent", "Mac")]["status"] == "outdated"

    def test_same_version_without_hash_is_unknown_not_ok(self):
        _, it = items(devices=[dev(agent_sha256=None)])
        assert it[("agent", "Mac")]["status"] == "unknown"

    def test_newer_runtime_differs_older_is_outdated(self):
        out, it = items(devices=[dev(runtime="version: x (build 12963, commit y)"),
                                 dev(id="Pi", runtime="version: x (build 11687, commit y)")])
        assert it[("runtime", "Mac")]["status"] == "differs"
        assert it[("runtime", "Pi")]["status"] == "outdated"
        assert out["outdated"] == 1 and out["differs"] == 1

    def test_offline_device_is_shown_not_counted(self):
        out, it = items(devices=[{"id": "Mac", "online": False}])
        assert it[("agent", "Mac")]["status"] == "offline" and out["outdated"] == 0

    def test_device_without_runtime(self):
        _, it = items(devices=[dev(runtime=None)])
        assert it[("runtime", "Mac")]["status"] == "missing"


def test_endpoint_compares_with_this_machines_agent(monkeypatch):
    import hashlib
    from fastapi.testclient import TestClient
    from backend.main import app
    from backend.routers import cluster, versions as R

    class Rec:
        id = "Mac"

    async def node(rec, method, path, body=None, timeout=10.0):
        return {"agent_version": "0.1.0", "runtime": {"llama_server": "version: x (build 1, commit y)"}}
    monkeypatch.setattr(cluster.REGISTRY, "all", lambda: [Rec()])
    monkeypatch.setattr(R, "agent_call", node)
    monkeypatch.setattr(R, "get_llamacpp_version", lambda: {"build_number": 12818})
    d = TestClient(app, client=("127.0.0.1", 50000)).get("/api/versions").json()
    assert d["coordinator"]["agent_sha256"] == hashlib.sha256(cluster._agent_bytes()).hexdigest()
    rows = {(r["kind"], r["where"]): r["status"] for r in d["items"]}
    assert rows[("agent", "Mac")] == "outdated" and rows[("runtime", "Mac")] == "outdated" and d["outdated"] == 2
