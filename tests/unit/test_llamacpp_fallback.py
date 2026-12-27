"""The gateway's load path with several llama.cpp versions (model_manager.get_or_load_model / _load_locked).

Owner 2026-12-10: when a model fails to load with the default version for a reason meaning "this version cannot run
this model" (unknown architecture, unknown pre-tokenizer, unsupported tensor type -- not memory, files, ports or GPUs),
the gateway tries a version known to run it, else the newest installed one, once, within the same request, and
remembers the outcome. The owner's choice for a model always wins (no fallback then)."""
import asyncio
import os
import types

import httpx
import pytest

from backend import llamacpp_service as S
from backend import model_manager as mm
from backend.state import state

PRETOKENIZER = ("llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: "
                "'qwen4'\nmain: exiting due to model loading error\n")
OOM = "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9216.00 MiB on device 0: cudaMalloc failed: out of memory\n"


def _version_script(path, build):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho 'version: 0.3.0-dev (build {build}, commit abc{build})'\n")
    path.chmod(0o755)
    return path


class Proc:
    def __init__(self, exited):
        self.exited, self.pid = exited, 4000 + (exited or 0)

    def poll(self):
        return self.exited

    def terminate(self):
        self.exited = 0

    kill = terminate


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Three versions (the setting = b12818, an own b13004, an own b12010), one model; Popen faked: a binary named in
    `fails` writes its failure into the log and ends, any other starts and answers /health."""
    old = _version_script(tmp_path / "llama.cpp-b12818" / "build" / "bin" / "llama-server", 12818)
    new = _version_script(tmp_path / "llama.cpp-b13004" / "build" / "bin" / "llama-server", 13004)
    older = _version_script(tmp_path / "llama.cpp-b12010" / "build" / "bin" / "llama-server", 12010)
    svc = S.RuntimeService(str(tmp_path / "rt.json"), str(tmp_path / "book.json"), str(old), str(tmp_path / "none"),
                           suggest_glob=str(tmp_path / "nothing*"), release_fetcher=lambda: {})
    monkeypatch.setattr(S, "RUNTIMES", svc)
    svc.register(str(tmp_path / "llama.cpp-b13004"))
    svc.register(str(tmp_path / "llama.cpp-b12010"))
    model = tmp_path / "models" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"
    model.parent.mkdir()
    model.write_bytes(b"GGUF" + b"\0" * 64)

    calls, fails = [], {}
    ports = iter(range(8123, 8200))
    real_popen = mm.subprocess.Popen

    def popen(cmd, env=None, stdout=None, **kw):
        if "--version" in cmd:           # asking a version for its build runs the (harmless) script
            return real_popen(cmd, env=env, stdout=stdout, **kw)
        calls.append(cmd[0])
        if cmd[0] in fails:
            stdout.write(fails[cmd[0]])
            stdout.flush()
            return Proc(1)
        return Proc(None)

    async def port():
        return next(ports)

    async def fast(_):
        return None

    async def gpus():
        return {"gpus": [{"index": 0, "free": 24000, "name": "NVIDIA GeForce RTX 3090"}]}

    async def free(gpu):
        return 24000

    from backend import gpu_share, llm_adapters
    monkeypatch.setattr(state, "managed_processes", {})
    monkeypatch.setattr(mm, "sys", types.SimpleNamespace(platform="linux"))
    monkeypatch.setattr(mm, "scan_all_gguf_paths", lambda: [])
    monkeypatch.setattr(mm, "gguf_has_bundled_mtp", lambda p: False)
    monkeypatch.setattr(llm_adapters, "for_model", lambda p, dirs: ([], None))
    monkeypatch.setattr(mm, "get_model_traits", lambda p: {})
    monkeypatch.setattr(mm, "estimate_kv_overhead_mb", lambda ctx, path=None: 100)
    monkeypatch.setattr(gpu_share, "ram_tables_mb", lambda p: 0)
    monkeypatch.setattr(mm, "fetch_gpu_status", gpus)
    monkeypatch.setattr(mm, "get_free_vram_for_gpu", free)
    monkeypatch.setattr(mm, "reserve_free_port", port)
    monkeypatch.setattr(mm, "LOGS_DIR", str(tmp_path))
    monkeypatch.setattr(S, "LOGS_DIR", str(tmp_path))
    monkeypatch.setattr(mm, "remember_origin", lambda *a: None)
    monkeypatch.setattr(mm, "reset_keep_alive", lambda *a: None)
    monkeypatch.setattr(mm, "visible_devices", lambda g: f"GPU-{g}")
    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    monkeypatch.setattr(mm.asyncio, "sleep", fast)
    monkeypatch.setattr(mm.httpclient, "AsyncClient",
                        lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    return types.SimpleNamespace(svc=svc, model=str(model), old=str(old), new=str(new), older=str(older),
                                 calls=calls, fails=fails)


def load(w):
    return asyncio.run(mm.get_or_load_model(w.model))


def cell(w, rid):
    return w.svc.book().entries(w.svc.key_for(w.model)).get(rid, {})


def test_the_default_runs_what_it_can(world):
    port = load(world)
    assert world.calls == [world.old]
    assert state.managed_processes[port]["runtime"] == "llama.cpp-b12818"
    assert state.managed_processes[port]["runtime_reason"] == "default"
    assert cell(world, "llama.cpp-b12818")["load"] == "ok"


def test_a_version_that_cannot_run_the_model_hands_over_to_the_newest_in_the_same_request(world):
    world.fails[world.old] = PRETOKENIZER
    port = load(world)
    assert world.calls == [world.old, world.new]
    info = state.managed_processes[port]
    assert info["runtime"] == "llama.cpp-b13004" and info["runtime_reason"] == "newest-untried"
    assert cell(world, "llama.cpp-b12818")["load"] == "unsupported"
    assert "unknown pre-tokenizer type: 'qwen4'" in cell(world, "llama.cpp-b12818")["error"]
    assert cell(world, "llama.cpp-b13004")["load"] == "ok"


def test_the_next_load_goes_straight_to_the_version_known_to_run_it(world):
    world.fails[world.old] = PRETOKENIZER
    first = load(world)
    asyncio.run(mm.stop_server_by_port(first))
    world.calls.clear()
    port = load(world)
    assert world.calls == [world.new] and state.managed_processes[port]["runtime_reason"] == "known-good"


def test_the_outcome_is_kept_on_disk(world):
    world.fails[world.old] = PRETOKENIZER
    load(world)
    again = S.RuntimeService(world.svc.config_file, world.svc.book_file, world.old, "/none")
    assert again.book().entries(world.svc.key_for(world.model))["llama.cpp-b12818"]["load"] == "unsupported"


def test_out_of_memory_is_not_a_reason_to_change_versions(world):
    world.fails[world.old] = OOM
    with pytest.raises(mm.LoadCrash) as e:
        load(world)
    assert e.value.failure.kind == "memory"
    assert world.calls == [world.old] and cell(world, "llama.cpp-b12818") == {}


def test_only_one_other_version_is_tried(world):
    world.fails[world.old] = PRETOKENIZER
    world.fails[world.new] = PRETOKENIZER
    with pytest.raises(Exception) as e:
        load(world)
    assert world.calls == [world.old, world.new]
    assert "b12818" in str(e.value.detail) and "b13004" in str(e.value.detail)
    assert cell(world, "llama.cpp-b13004")["load"] == "unsupported"


def test_the_owners_choice_wins_and_is_never_replaced(world):
    world.svc.set_pin(os.path.basename(world.model), "llama.cpp-b12010")
    world.fails[world.older] = PRETOKENIZER
    with pytest.raises(mm.LoadCrash):
        load(world)
    assert world.calls == [world.older]


def test_the_owners_choice_is_used(world):
    world.svc.set_pin(os.path.basename(world.model), "llama.cpp-b13004")
    port = load(world)
    assert world.calls == [world.new] and state.managed_processes[port]["runtime_reason"] == "pinned"


def test_another_default_chosen_in_the_dashboard(world):
    world.svc.set_default("llama.cpp-b13004")
    load(world)
    assert world.calls == [world.new]


def test_the_libraries_beside_the_chosen_binary_come_first(world, monkeypatch):
    seen = {}
    real = mm.subprocess.Popen

    def popen(cmd, env=None, **kw):
        if "--version" not in cmd:
            seen["env"] = env
        return real(cmd, env=env, **kw)
    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    world.svc.set_default("llama.cpp-b13004")
    load(world)
    assert seen["env"]["LD_LIBRARY_PATH"].split(os.pathsep)[0] == os.path.dirname(world.new)


def test_speeds_of_real_runs_are_read_from_the_log_when_it_stops(world, tmp_path):
    port = load(world)
    (tmp_path / f"llama-server-{port}.log").write_text(
        "prompt eval time =  200.00 ms /   512 tokens (    0.39 ms per token,  2560.00 tokens per second)\n"
        "       eval time = 1600.00 ms /   200 tokens (    8.00 ms per token,   125.00 tokens per second)\n")
    world.svc.gpu_names = {0: "NVIDIA GeForce RTX 3090"}
    asyncio.run(mm.stop_server_by_port(port))
    s = world.svc.book().summary(world.svc.key_for(world.model))["llama.cpp-b12818"]["speeds"]
    assert s == {"RTX 3090": {"prompt": 2560.0, "gen": 125.0, "runs": 1, "at": s["RTX 3090"]["at"]}}


def test_an_adopted_server_is_known_by_its_binary(world):
    assert mm._runtime_id_of([world.new, "-m", world.model]) == "llama.cpp-b13004"
    assert mm._runtime_id_of(["/usr/bin/llama-server"]) is None


def test_a_probe_has_an_instance_of_its_own(world):
    port = load(world)
    rt = world.svc.get("llama.cpp-b13004")
    probe_port = asyncio.run(mm.load_for_probe(world.model, rt))
    assert probe_port != port and state.managed_processes[probe_port]["probe"]
    assert world.calls == [world.old, world.new]
    # and requests never land on it
    asyncio.run(mm.stop_server_by_port(port))
    world.calls.clear()
    again = load(world)
    assert again != probe_port and world.calls == [world.old]


def test_prompt_states_give_a_chat_model_its_own_folder_when_switched_on(world, monkeypatch, tmp_path):
    # owner 2026-12-12: warmed prompts kept across a restart, as an option (backend/prompt_states.py)
    cmds = []
    inner = mm.subprocess.Popen

    def popen(cmd, *a, **kw):
        cmds.append(cmd)
        return inner(cmd, *a, **kw)
    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    monkeypatch.setattr(mm, "PROMPT_STATES_DIR", str(tmp_path / "states"))
    monkeypatch.delenv("AI_SERVE_PROMPT_STATES", raising=False)
    port = load(world)
    assert "--slot-save-path" not in cmds[-1] and state.managed_processes[port].get("prompt_state_dir") is None
    state.managed_processes.clear()
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES", "on")
    port = load(world)
    folder = cmds[-1][cmds[-1].index("--slot-save-path") + 1]
    assert folder.startswith(str(tmp_path / "states")) and os.path.isdir(folder)
    assert state.managed_processes[port]["prompt_state_dir"] == folder
    assert oct(os.stat(folder).st_mode & 0o777) == "0o700"


def test_the_reservation_counts_the_drafter_and_the_picture_part_too(world, monkeypatch):
    """Reported from a Mac 2026-12-19, found here too: a load reserved the model and its context only. Glimmer 1.5's
    DFlash drafter (1.9 GB) and picture part (2.1 GB) were left out, so the first load asked for 4 GB too little."""
    import os
    folder = os.path.dirname(world.model)
    model = os.path.join(folder, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    draft = os.path.join(folder, "dflash-Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
    mmproj = os.path.join(folder, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL-mmproj-Q8_0.gguf")
    for path, mb in ((model, 15000), (draft, 1800), (mmproj, 2000)):     # sparse files of these sizes
        with open(path, "wb") as f:
            f.write(b"GGUF")
            f.truncate(mb * 1024 * 1024)
    monkeypatch.setattr(mm, "scan_all_gguf_paths", lambda: [model, draft, mmproj])
    asked = []

    async def reserve(gpu_id, preferred, need_mb, label):
        asked.append(need_mb)
        return None, None                      # no manager answer: measured room (24000) decides
    monkeypatch.setattr(mm, "_reserve_for_load", reserve)
    asyncio.run(mm.get_or_load_model(model))
    assert asked and asked[0] >= 15000 + 1800 + 2000 + 100 - 50       # model + drafter + picture part + context
