"""The dashboard's llama.cpp versions (backend/routers/llamacpp.py + backend/llamacpp_service.py): the list with the
default, adding an own build by its folder, the per-model choice, the model x version table, the newest release as a
hint, installing it and probing a model on a version. Rules: test_llamacpp_runtimes.py; the load path:
test_llamacpp_fallback.py."""
import asyncio
import os
import types

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import llamacpp_service as S


def _version_script(path, build):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho 'version: 0.3.0-dev (build {build}, commit c{build})'\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def svc(tmp_path, monkeypatch):
    setting = _version_script(tmp_path / "home" / "llama.cpp-b12818" / "build" / "bin" / "llama-server", 12818)
    (setting.parent / "libggml-cuda.so").write_text("")
    _version_script(tmp_path / "home" / "llama.cpp-b13004" / "build" / "bin" / "llama-server", 13004)
    s = S.RuntimeService(str(tmp_path / "rt.json"), str(tmp_path / "book.json"), str(setting),
                         str(tmp_path / "runtimes"), suggest_glob=str(tmp_path / "home" / "llama.cpp*"),
                         release_fetcher=lambda: {"tag_name": "b13110"})
    monkeypatch.setattr(S, "RUNTIMES", s)
    s.home = tmp_path / "home"
    s.tmp = tmp_path
    return s


@pytest.fixture
def models(tmp_path, monkeypatch):
    from backend import model_manager as mm
    d = tmp_path / "models"
    d.mkdir()
    rows = []
    for name in ("Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "gemma-4-12b-it-qat-q4_0.gguf"):
        (d / name).write_bytes(b"GGUF" + b"\0" * 10)
        rows.append({"name": name, "path": str(d / name)})
    monkeypatch.setattr(mm, "_model_files", lambda: rows)

    async def no_gpus():
        return {"gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "free": 1}]}
    monkeypatch.setattr(mm, "fetch_gpu_status", no_gpus)
    return rows


@pytest.fixture
def client(svc, models):
    from backend.main import app
    return TestClient(app, client=("127.0.0.1", 50000))


def test_the_list_starts_with_the_setting_as_default(client, svc):
    d = client.get("/api/llamacpp").json()
    assert d["default"] == "llama.cpp-b12818"
    [r] = d["runtimes"]
    assert (r["build"], r["commit"], r["source"], r["backend"], r["default"]) == (12818, "c12818", "setting", "cuda", True)
    assert [s["name"] for s in d["suggestions"]] == ["llama.cpp-b13004"]     # found in the home folder, not added
    assert [m["name"] for m in d["models"]] == ["gemma-4-12b-it-qat-q4_0.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]
    assert d["models"][0]["choice"] == {"runtime": "llama.cpp-b12818", "reason": "default", "note": ""}


def test_an_own_build_is_added_by_its_folder(client, svc):
    r = client.post("/api/llamacpp/runtimes", json={"folder": str(svc.home / "llama.cpp-b13004")})
    assert r.status_code == 200, r.text
    assert (r.json()["id"], r.json()["build"], r.json()["source"]) == ("llama.cpp-b13004", 13004, "build")
    d = client.get("/api/llamacpp").json()
    assert [x["id"] for x in d["runtimes"]] == ["llama.cpp-b12818", "llama.cpp-b13004"] and d["suggestions"] == []
    assert S.RUNTIMES.config()["folders"] == [str(svc.home / "llama.cpp-b13004")]


@pytest.mark.parametrize("body", [{"folder": "relative/path"}, {"folder": "/no/such/folder"}, {"folder": 3},
                                  {"folder": "/tmp", "extra": 1}, []])
def test_bad_folders_are_refused(client, body):
    assert client.post("/api/llamacpp/runtimes", json=body).status_code == 400


def test_a_folder_whose_server_points_elsewhere_is_refused(client, svc):
    outside = _version_script(svc.tmp / "elsewhere" / "llama-server", 1)
    (svc.tmp / "trap" / "build" / "bin").mkdir(parents=True)
    os.symlink(outside, svc.tmp / "trap" / "build" / "bin" / "llama-server")
    r = client.post("/api/llamacpp/runtimes", json={"folder": str(svc.tmp / "trap")})
    assert r.status_code == 400 and "outside" in r.json()["detail"]


@pytest.mark.parametrize("access", ["API key", None, "open path (own credential)"])
def test_only_the_owner_at_home_adds_programs(access):
    from backend.routers.llamacpp import _owner_at_home
    req = types.SimpleNamespace(state=types.SimpleNamespace(access=access), headers={})
    with pytest.raises(HTTPException) as e:
        _owner_at_home(req)
    assert e.value.status_code == 403


def test_the_owner_at_home_may():
    from backend.routers.llamacpp import _owner_at_home
    _owner_at_home(types.SimpleNamespace(state=types.SimpleNamespace(access="this machine"), headers={}))


def test_the_default_and_removing(client, svc):
    client.post("/api/llamacpp/runtimes", json={"folder": str(svc.home / "llama.cpp-b13004")})
    assert client.put("/api/llamacpp/default", json={"runtime": "llama.cpp-b13004"}).json()["default"] == "llama.cpp-b13004"
    assert client.delete("/api/llamacpp/runtimes/llama.cpp-b13004").status_code == 409       # the default stays
    assert client.put("/api/llamacpp/default", json={"runtime": "nope"}).status_code == 404
    assert client.put("/api/llamacpp/default", json={"runtime": None}).json()["default"] == "llama.cpp-b12818"
    r = client.delete("/api/llamacpp/runtimes/llama.cpp-b13004")
    assert r.status_code == 200 and r.json()["files"] == "kept"
    assert os.path.exists(svc.home / "llama.cpp-b13004" / "build" / "bin" / "llama-server")
    assert [x["id"] for x in client.get("/api/llamacpp").json()["runtimes"]] == ["llama.cpp-b12818"]
    assert client.delete("/api/llamacpp/runtimes/llama.cpp-b13004").status_code == 404


def test_the_setting_can_leave_the_list_once_another_is_default(client, svc):
    client.post("/api/llamacpp/runtimes", json={"folder": str(svc.home / "llama.cpp-b13004")})
    client.put("/api/llamacpp/default", json={"runtime": "llama.cpp-b13004"})
    assert client.delete("/api/llamacpp/runtimes/llama.cpp-b12818").status_code == 200
    assert [x["id"] for x in client.get("/api/llamacpp").json()["runtimes"]] == ["llama.cpp-b13004"]


def test_a_per_model_choice(client, svc, models):
    client.post("/api/llamacpp/runtimes", json={"folder": str(svc.home / "llama.cpp-b13004")})
    name = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"
    assert client.put("/api/llamacpp/pins", json={"model": name, "runtime": "llama.cpp-b13004"}).status_code == 200
    row = {m["name"]: m for m in client.get("/api/llamacpp").json()["models"]}[name]
    assert row["pin"] == "llama.cpp-b13004" and row["choice"]["reason"] == "pinned"
    assert client.put("/api/llamacpp/pins", json={"model": name, "runtime": None}).status_code == 200
    assert {m["name"]: m for m in client.get("/api/llamacpp").json()["models"]}[name]["pin"] is None
    assert client.put("/api/llamacpp/pins", json={"model": "/etc/passwd", "runtime": None}).status_code == 404
    assert client.put("/api/llamacpp/pins", json={"model": name, "runtime": "nope"}).status_code == 404


def test_removing_a_version_drops_the_choices_naming_it(client, svc):
    client.post("/api/llamacpp/runtimes", json={"folder": str(svc.home / "llama.cpp-b13004")})
    client.put("/api/llamacpp/pins", json={"model": "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "runtime": "llama.cpp-b13004"})
    client.delete("/api/llamacpp/runtimes/llama.cpp-b13004")
    assert S.RUNTIMES.config()["pins"] == {}


def test_the_table_shows_what_is_known(client, svc, models):
    path = models[0]["path"]
    svc.record_load(path, "llama.cpp-b12818", "unsupported", "unknown pre-tokenizer type: 'qwen4'")
    row = {m["name"]: m for m in client.get("/api/llamacpp").json()["models"]}[models[0]["name"]]
    assert row["cells"]["llama.cpp-b12818"]["load"] == "unsupported"
    assert "qwen4" in row["cells"]["llama.cpp-b12818"]["error"]


def test_the_newest_release_is_a_hint(svc):
    async def go():
        svc.release_hint()                 # starts the check in the background
        await asyncio.sleep(0.05)
        await svc.refresh()
        return svc.release_hint()
    h = asyncio.run(go())
    assert (h["tag"], h["build"], h["newest_installed"], h["newer"]) == ("b13110", 13110, 12818, True)


def test_no_network_is_said_calmly(svc):
    def boom():
        raise OSError("offline")
    svc.release_fetcher = boom

    async def go():
        svc.release_hint()
        await asyncio.sleep(0.05)
        return svc.release_hint()
    h = asyncio.run(go())
    assert h["newer"] is False and "offline" in h["error"]


def test_installing_puts_the_release_into_runtimes(svc, monkeypatch):
    from installer import llamacpp as installer

    def fake_install(runtimes_dir, variant, report):
        report.log("  llama.cpp b13110 (cuda-12.4) in ...")
        report.progress("llama-b13110-bin-ubuntu-cuda-12.4-x64.tar.gz", 5, 10)
        return _version_script(runtimes_dir / "b13110-cuda-12.4" / "files" / "llama-b13110" / "llama-server", 13110)
    monkeypatch.setattr(installer, "install", fake_install)
    job = {"state": "running", "log": [], "done": 0, "total": 0}
    svc._install(job)
    assert job["state"] == "done" and job["done"] == 5 and job["log"]
    asyncio.run(svc.refresh())
    r = svc.get("b13110-cuda-12.4")
    assert r is not None and r.source == "release" and r.build == 13110
    assert svc.default_id() == "llama.cpp-b12818"         # never the default by itself


def test_an_install_refused_by_the_installer_says_why(svc, monkeypatch):
    from installer import llamacpp as installer

    def refused(*a):
        raise SystemExit("llama-b13110-bin-ubuntu-cuda-12.4-x64.tar.gz: checksum mismatch -- nothing installed")
    monkeypatch.setattr(installer, "install", refused)
    job = {"state": "running", "log": []}
    svc._install(job)
    assert job["state"] == "failed" and "checksum" in job["error"]


def test_install_and_probe_validation(client, svc):
    assert client.post("/api/llamacpp/probe", json={"model": "nope.gguf", "runtime": "llama.cpp-b12818"}).status_code == 404
    assert client.post("/api/llamacpp/probe", json={"model": "gemma-4-12b-it-qat-q4_0.gguf",
                                                    "runtime": "nope"}).status_code == 404
    assert client.post("/api/llamacpp/probe", json={"model": "x"}).status_code == 400


def test_a_probe_goes_into_the_table(svc, models, monkeypatch):
    async def fake_probe(path, runtime, job):
        job["state"] = "asking"
        return {"loaded": True, "passed": True, "answer": "Sofia.", "gen_tps": 120.0, "kind": "chat"}
    monkeypatch.setattr(S, "probe", fake_probe)

    async def go():
        job = svc.start_probe(models[1]["path"], "llama.cpp-b12818")
        with pytest.raises(RuntimeError):
            svc.start_probe(models[1]["path"], "llama.cpp-b12818")      # one at a time, no queue
        for _ in range(50):
            await asyncio.sleep(0.01)
            if job["state"] == "done":
                break
        return job
    job = asyncio.run(go())
    assert job["state"] == "done" and job["result"]["passed"]
    cell = svc.book().entries(svc.key_for(models[1]["path"]))["llama.cpp-b12818"]
    assert cell["probe"]["answer"] == "Sofia." and cell["load"] == "ok"


def test_a_probe_without_room_says_nothing_about_the_version(svc, models, monkeypatch):
    async def no_room(path, runtime, job):
        return {"loaded": False, "failure": "no-room", "error": "No room"}
    monkeypatch.setattr(S, "probe", no_room)

    async def go():
        job = svc.start_probe(models[1]["path"], "llama.cpp-b12818")
        for _ in range(50):
            await asyncio.sleep(0.01)
            if job["state"] == "failed":
                break
        return job
    assert asyncio.run(go())["state"] == "failed"
    assert svc.book().entries(svc.key_for(models[1]["path"])) == {}


def test_the_probe_picture_is_a_real_png():
    import struct
    import zlib
    png = S.red_png(8)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (8, 8)
    idat = png[png.index(b"IDAT") + 4:png.index(b"IEND") - 8]
    assert zlib.decompress(idat)[:4] == b"\x00\xff\x00\x00"


def test_tokenizing_uses_the_tokenizer_of_the_version_the_model_loads_with(svc, models):
    tok = svc.home / "llama.cpp-b13004" / "build" / "bin" / "llama-tokenize"
    tok.write_text("#!/bin/sh\n")
    tok.chmod(0o755)
    svc.register(str(svc.home / "llama.cpp-b13004"))
    path = models[0]["path"]
    assert svc.tokenize_bin(path) != str(tok)
    svc.set_pin(os.path.basename(path), "llama.cpp-b13004")
    assert svc.tokenize_bin(path) == str(tok)


def test_status_says_which_version_an_instance_runs(client, monkeypatch):
    from backend.state import state

    class Alive:
        pid = 1

        def poll(self):
            return None
    monkeypatch.setattr(state, "managed_processes", {
        9999: {"process": Alive(), "model": "/m/x.gguf", "runtime": "llama.cpp-b13004", "runtime_reason": "known-good"}})
    inst = client.get("/api/status").json()["instances"][0]
    assert (inst["runtime"], inst["runtime_reason"]) == ("llama.cpp-b13004", "known-good")


def test_a_start_by_hand_is_watched_and_its_outcome_goes_into_the_table(tmp_path, monkeypatch):
    # found live 2026-12-10: /api/start answers at once, so a llama-server that then crashed (Qwen4 on b12818:
    # "unknown pre-tokenizer type") left the table empty; the start is now watched until ready or gone
    import asyncio
    from backend.routers import dashboard
    from backend.llamacpp_service import RUNTIMES
    seen = []
    monkeypatch.setattr(RUNTIMES, "record_load", lambda path, rid, outcome, error=None:
                        seen.append((rid, outcome, error)))

    class Gone:
        def poll(self):
            return 1
    log = tmp_path / "crash.log"
    log.write_text("llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer "
                   "type: 'qwen4'\nsrv  load_model: failed to load model\n", encoding="utf-8")

    async def never_ready(port):
        return False
    asyncio.run(dashboard._watch_start(Gone(), 1, "/m/q.gguf", "llama.cpp-b1", str(log), never_ready, poll_s=0))
    assert seen == [("llama.cpp-b1", "unsupported", "llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'")]

    class Running:
        def poll(self):
            return None

    async def ready(port):
        return True
    seen.clear()
    asyncio.run(dashboard._watch_start(Running(), 1, "/m/q.gguf", "llama.cpp-b1", str(log), ready, poll_s=0))
    assert seen == [("llama.cpp-b1", "ok", None)]

    log.write_text("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000 MiB: cudaMalloc failed: out of memory\n",
                   encoding="utf-8")
    seen.clear()
    asyncio.run(dashboard._watch_start(Gone(), 1, "/m/q.gguf", "llama.cpp-b1", str(log), never_ready, poll_s=0))
    assert seen == []          # out of memory says nothing about the version
