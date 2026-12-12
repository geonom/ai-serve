"""Installing a plugin end to end (backend/plugins/install_jobs.py): a local copy stands in for `git clone`, setup.sh
really runs. The flow runs in one event loop (no gateway start-up); who may and what is accepted go through HTTP.
Rules: test_plugin_install.py."""
import asyncio
import json
import shutil

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.plugins import install as I
from backend.plugins import install_jobs as J
from backend.plugins import sources as S

MANIFEST = {"id": "demo-plugin", "name": "Demo", "port": 8199, "command": ["./run.sh"], "match": ["run.sh"],
            "provides": {"translate": {"catalog": "/v1/catalog", "translate": "/v1/translate"}}}
URL = {"url": "https://example.org/someone/demo-plugin"}


@pytest.fixture
def env(monkeypatch, tmp_path):
    plugins, logs, src = tmp_path / "plugins", tmp_path / "logs", tmp_path / "upstream"
    monkeypatch.setattr(config, "PLUGINS_DIR", str(plugins))
    monkeypatch.setattr(J, "_logs_dir", lambda: logs)
    monkeypatch.setattr(J, "clone", lambda url, dest: shutil.copytree(src, dest))
    J.JOBS.clear()

    def make(setup=None, manifest=MANIFEST):
        src.mkdir()
        (src / "llama-serve.service.json").write_text(json.dumps(manifest))
        (src / "run.sh").write_text("#!/bin/sh\n")
        (src / "run.sh").chmod(0o755)
        if setup is not None:
            (src / "setup.sh").write_text(setup)
    yield make, plugins
    for p in list(J._procs.values()):
        p.kill()


async def until(job_id, states, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        j = J.public(J.JOBS[job_id])
        if j["state"] in states:
            return j
        await asyncio.sleep(0.05)
    raise AssertionError(f"still {J.JOBS[job_id]['state']}")


def target(body=URL):
    srcs, _ = S.load(None)
    return I.target(body, srcs, set(), "linux")


def test_clone_plan_yes_setup(env):
    make, plugins = env
    make(setup="#!/bin/bash\necho fetching models\ntouch done.marker\n")

    async def scenario():
        job = await J.start(target())
        assert job["state"] == "cloning"
        j = await until(job["id"], {"awaiting_confirmation", "failed"})
        assert j["state"] == "awaiting_confirmation", j
        assert j["plan"]["setup"]["command"] == ["bash", "setup.sh"] and j["plan"]["manifest_id"] == "demo-plugin"
        assert "Nothing of it ran yet" in j["plan"]["warning"]
        assert not (plugins / "demo-plugin" / "done.marker").exists()          # nothing ran before the yes
        await J.confirm(job["id"])
        j = await until(job["id"], {"done", "failed"})
        assert j["state"] == "done" and "fetching models" in j["output"]
    asyncio.run(scenario())
    assert (plugins / "demo-plugin" / "done.marker").exists()


def test_declined_keeps_the_folder_and_runs_nothing(env):
    make, plugins = env
    make(setup="#!/bin/bash\ntouch ran\n")

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        j = J.decline(job["id"])
        assert j["state"] == "declined" and "kept" in j["note"]
        with pytest.raises(I.InstallError) as e:
            await J.confirm(job["id"])
        assert e.value.status == 409
    asyncio.run(scenario())
    assert (plugins / "demo-plugin").is_dir() and not (plugins / "demo-plugin" / "ran").exists()


def test_a_failing_setup_is_failed(env):
    make, _ = env
    make(setup="#!/bin/bash\necho broken >&2\nexit 3\n")

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        return await until(job["id"], {"done", "failed"})
    j = asyncio.run(scenario())
    assert j["state"] == "failed" and "3" in j["error"] and "broken" in j["output"]


def test_cancel_stops_setup(env):
    make, plugins = env
    make(setup="#!/bin/bash\nsleep 30\ntouch late\n")

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        j = J.cancel(job["id"])
        assert j["state"] == "cancelled"
        await asyncio.sleep(0.3)
    asyncio.run(scenario())
    assert not J._procs and not (plugins / "demo-plugin" / "late").exists()


def test_without_setup_script_it_still_waits_for_the_owners_yes(env):
    """Security review 2026-12-09: a repo without setup.sh went straight to done -- no plan shown, no yes asked --
    and its start command then ran whenever its ability was needed. Now it waits like any other, its plan names the
    command, and until the yes the folder is marked not set up (so nothing starts it)."""
    from installer import plugins as P
    make, plugins = env
    make()

    async def scenario():
        job = await J.start(target())
        j = await until(job["id"], {"done", "failed", "awaiting_confirmation"})
        assert j["state"] == "awaiting_confirmation" and j["plan"]["setup"] is None
        assert "./run.sh" in j["plan"]["warning"]
        assert not P.is_set_up(plugins / "demo-plugin")
        await J.confirm(job["id"])
        return J.public(J.JOBS[job["id"]])
    assert asyncio.run(scenario())["state"] == "done"
    assert P.is_set_up(plugins / "demo-plugin")


def test_a_declined_plugin_without_setup_stays_not_set_up(env):
    from installer import plugins as P
    make, plugins = env
    make()

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        return J.decline(job["id"])
    assert asyncio.run(scenario())["state"] == "declined"
    assert not P.is_set_up(plugins / "demo-plugin")


def _here(plugins, setup=None):
    """A folder cloned earlier and not confirmed: as `add` leaves it."""
    from installer import plugins as P
    d = plugins / "demo-plugin"
    d.mkdir(parents=True)
    (d / "llama-serve.service.json").write_text(json.dumps(MANIFEST))
    (d / "run.sh").write_text("#!/bin/sh\n")
    (d / "run.sh").chmod(0o755)
    if setup is not None:
        (d / "setup.sh").write_text(setup)
    P.mark_not_set_up(d)
    return d


def test_a_folder_here_gets_its_plan_again_and_the_yes_runs_its_setup(env, monkeypatch):
    from installer import plugins as P
    _, plugins = env
    monkeypatch.setattr(J, "clone", lambda url, dest: pytest.fail("cloned again"))
    d = _here(plugins, setup="#!/bin/bash\necho later\ntouch ran\n")

    async def scenario():
        job = await J.start(I.Target("demo-plugin", "", None, (), resume=True))
        j = await until(job["id"], {"awaiting_confirmation", "failed"})
        assert j["state"] == "awaiting_confirmation" and j["plan"]["setup"]["command"] == ["bash", "setup.sh"]
        assert not (d / "ran").exists()
        await J.confirm(job["id"])
        return await until(job["id"], {"done", "failed"})
    assert asyncio.run(scenario())["state"] == "done"
    assert (d / "ran").exists() and P.is_set_up(d)


def test_a_folder_here_without_setup_is_started_only_after_the_yes(env):
    from installer import plugins as P
    _, plugins = env
    d = _here(plugins)

    async def scenario():
        job = await J.start(I.Target("demo-plugin", "", None, (), resume=True))
        j = await until(job["id"], {"awaiting_confirmation", "failed"})
        assert "./run.sh" in j["plan"]["warning"] and j["plan"]["start"] == ["./run.sh"]
        assert not P.is_set_up(d)
        await J.confirm(job["id"])
    asyncio.run(scenario())
    assert P.is_set_up(d)


def test_an_invalid_manifest_fails_and_leaves_nothing(env):
    make, plugins = env
    make(manifest={"id": "BAD"})

    async def scenario():
        job = await J.start(target())
        return await until(job["id"], {"failed"})
    assert "manifest" in asyncio.run(scenario())["error"] and not (plugins / "demo-plugin").exists()


def test_existing_folder_is_never_overwritten(env):
    make, plugins = env
    make()
    (plugins / "demo-plugin").mkdir(parents=True)
    (plugins / "demo-plugin" / "mine.txt").write_text("keep")

    async def scenario():
        job = await J.start(target())
        return await until(job["id"], {"failed"})
    assert "exists" in asyncio.run(scenario())["error"] and (plugins / "demo-plugin" / "mine.txt").exists()


def test_one_install_of_a_folder_at_a_time(env):
    make, _ = env
    make(setup="#!/bin/bash\n")

    async def scenario():
        await J.start(target())
        with pytest.raises(I.InstallError) as e:
            await J.start(target())
        assert e.value.status == 409
    asyncio.run(scenario())


# --- through HTTP: who may, what is accepted --------------------------------------------------------------------

def client():
    return TestClient(app, client=("127.0.0.1", 50000))


def test_only_at_home(env, monkeypatch):
    from backend.plugins import install as I
    monkeypatch.setattr(I, "DELEGATED_HEADERS", ["x-acting-for"])
    J.JOBS.clear()
    r = client().post("/api/plugins/add", json=URL, headers={"X-Acting-For": "someone"})
    assert r.status_code == 403 and "only possible for the owner" in r.json()["detail"] and not J.JOBS
    r = client().post("/api/plugins/add/x/confirm", headers={"X-Acting-For": "someone"})
    assert r.status_code == 403


def test_bad_bodies_and_unknown_jobs(env):
    c = client()
    assert c.post("/api/plugins/add", json={"url": "file:///etc"}).status_code == 400
    assert c.post("/api/plugins/add", json={"id": "nope"}).status_code == 400
    assert c.post("/api/plugins/add/nope/confirm").status_code == 404
    assert c.get("/api/plugins/add/nope").status_code == 404
    assert c.post("/api/plugins/add/nope/explode").status_code in (404,)


def test_a_bundled_folder_is_adopted_in_place(env, monkeypatch):
    """Step A4: plugins/tts-serve from the time the plugins came bundled -- its code gone after a pull, its venv
    and voices still there -- is turned into a clone of ai-serve-tts in place, not cloned a second time."""
    make, plugins = env
    make()
    old = plugins / "tts-serve"
    (old / ".venv").mkdir(parents=True)
    (old / "voices").mkdir()
    (old / "voices" / "mine.wav").write_text("keep")
    adopted = []

    def adopt_into(url, dest):
        adopted.append((url, dest.name))
        return P_describe_like(dest)
    monkeypatch.setattr(J, "adopt_into", adopt_into)
    srcs, _ = S.load(None)
    tg = I.target({"id": "ai-serve-tts"}, srcs, set(), "linux")

    async def scenario():
        job = await J.start(tg)
        assert job["mode"] == "adopt" and job["folder"] == "tts-serve"
        return await until(job["id"], {"done", "failed", "awaiting_confirmation"})
    j = asyncio.run(scenario())
    assert adopted == [("https://github.com/geonom/ai-serve-tts", "tts-serve")], j
    assert (old / "voices" / "mine.wav").read_text() == "keep" and not (plugins / "ai-serve-tts").exists()


def P_describe_like(dest):
    return {"id": "tts-serve", "name": "tts-serve", "dir": str(dest), "port": 8050, "command": ["./run.sh"],
            "provides": ["tts"], "setup": False}


def test_a_running_setup_reports_what_it_downloaded_so_far(env, monkeypatch):
    # owner 2026-12-08: installing the video plugin showed only setup.sh's last line ("1 / 9285 MB" for minutes);
    # the gateway measures what lands in the plugin's folder and the model caches, against the offer's size if known
    make, plugins = env
    make(setup="#!/bin/bash\nfor i in 1 2 3 4 5 6; do head -c 300000 /dev/zero > part$i.bin; sleep 0.3; done\n")
    monkeypatch.setattr(J, "PROGRESS_EVERY_S", 0.1)

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        seen = []
        for _ in range(60):
            j = J.public(J.JOBS[job["id"]])
            if j["state"] != "setting_up":
                break
            if j.get("progress"):
                seen.append(j["progress"])
            await asyncio.sleep(0.05)
        assert seen and seen[-1]["done_mb"] > 0 and seen[-1]["estimated"] is True
        assert seen[-1]["total_mb"] is None                       # added by URL: no size known
        assert seen[0]["done_mb"] <= seen[-1]["done_mb"]
        assert "progress" not in J.public(J.JOBS[job["id"]]) or J.JOBS[job["id"]]["state"] == "setting_up"
    asyncio.run(scenario())


# --- a shaky connection (owner 2026-12-12, on a train) -----------------------------------------------------------

FLAKY_SETUP = """#!/bin/bash
# fails like uv on a train the first time, works the second
if [ ! -f tried ]; then touch tried; echo "error: Request failed after 3 retries"; echo "  cause: operation timed out"; exit 2; fi
touch done.marker
"""


@pytest.fixture
def net(monkeypatch):
    state = {"up": True, "probes": 0}

    def probe(urls):
        state["probes"] += 1
        return state["up"]
    monkeypatch.setattr(J, "network_up", probe)
    monkeypatch.setattr(J, "NET_POLL_S", 0.05)
    return state


def test_a_setup_that_lost_the_network_waits_and_goes_on_by_itself(env, net):
    make, plugins = env
    make(setup=FLAKY_SETUP)
    net["up"] = False

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        j = await until(job["id"], {"waiting_for_network", "failed", "done"})
        assert j["state"] == "waiting_for_network" and "timed out" in " ".join(j["output"])
        net["up"] = True                                   # the train leaves the tunnel
        return await until(job["id"], {"done", "failed"})
    j = asyncio.run(scenario())
    assert j["state"] == "done" and j["attempt"] == 2
    assert (plugins / "demo-plugin" / "done.marker").exists()


def test_waiting_for_the_network_ends_after_a_while_and_can_be_tried_again(env, net, monkeypatch):
    make, plugins = env
    make(setup=FLAKY_SETUP)
    net["up"] = False
    monkeypatch.setattr(J, "NET_GIVE_UP_S", 0.3)

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        j = await until(job["id"], {"failed", "done"})
        assert j["state"] == "failed" and j["retryable"] and j["network"]
        net["up"] = True
        await J.retry(job["id"])
        return await until(job["id"], {"done", "failed"})
    assert asyncio.run(scenario())["state"] == "done"


def test_any_failed_setup_can_be_tried_again(env):
    make, plugins = env
    make(setup="#!/bin/bash\nif [ ! -f tried ]; then touch tried; echo broken; exit 3; fi\ntouch done.marker\n")

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        j = await until(job["id"], {"done", "failed"})
        assert j["state"] == "failed" and j["retryable"] and not j["network"]   # not the network: no waiting
        await J.retry(job["id"])
        return await until(job["id"], {"done", "failed"})
    assert asyncio.run(scenario())["state"] == "done"


def test_a_failed_clone_can_be_tried_again(env, net, monkeypatch):
    from installer import plugins as P
    make, plugins = env
    make(setup="#!/bin/bash\ntrue\n")
    calls = []

    def clone(url, dest):
        calls.append(url)
        if len(calls) == 1:
            raise P.PluginError("fatal: repository not found", network=False)
        shutil.copytree(plugins.parent / "upstream", dest)
    monkeypatch.setattr(J, "clone", clone)

    async def scenario():
        job = await J.start(target())
        j = await until(job["id"], {"failed", "awaiting_confirmation"})
        assert j["state"] == "failed" and j["retryable"] and "not found" in j["error"]
        await J.retry(job["id"])
        return await until(job["id"], {"awaiting_confirmation", "failed"})
    assert asyncio.run(scenario())["state"] == "awaiting_confirmation"


def test_a_clone_without_network_waits_for_it(env, net, monkeypatch):
    from installer import plugins as P
    make, plugins = env
    make(setup="#!/bin/bash\ntrue\n")
    net["up"] = False
    calls = []

    def clone(url, dest):
        calls.append(url)
        if not net["up"]:
            raise P.PluginError("fatal: unable to access: Could not resolve host: github.com", network=True)
        shutil.copytree(plugins.parent / "upstream", dest)
    monkeypatch.setattr(J, "clone", clone)

    async def scenario():
        job = await J.start(target())
        j = await until(job["id"], {"waiting_for_network", "failed"})
        assert j["state"] == "waiting_for_network"
        net["up"] = True
        return await until(job["id"], {"awaiting_confirmation", "failed"})
    assert asyncio.run(scenario())["state"] == "awaiting_confirmation"


def test_waiting_for_the_network_can_be_stopped(env, net):
    make, plugins = env
    make(setup=FLAKY_SETUP)
    net["up"] = False

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        await J.confirm(job["id"])
        await until(job["id"], {"waiting_for_network"})
        j = J.cancel(job["id"])
        net["up"] = True
        await asyncio.sleep(0.3)
        return j, J.public(J.JOBS[job["id"]])
    j, later = asyncio.run(scenario())
    assert j["state"] == later["state"] == "cancelled"
    assert not (plugins / "demo-plugin" / "done.marker").exists()


def test_only_a_failed_install_can_be_tried_again(env):
    make, _ = env
    make(setup="#!/bin/bash\ntrue\n")

    async def scenario():
        job = await J.start(target())
        await until(job["id"], {"awaiting_confirmation"})
        with pytest.raises(I.InstallError) as e:
            await J.retry(job["id"])
        assert e.value.status == 409
    asyncio.run(scenario())
