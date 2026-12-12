"""Install jobs (I/O) for backend/plugins/install.py's rules: clone + check, wait for the owner's yes, then setup.sh
with its output in logs/plugin-setup-<folder>.log. In memory only (a gateway restart forgets the jobs; the folders
stay). Tests: tests/unit/test_plugin_install_jobs.py."""
from __future__ import annotations

import asyncio
import logging
import os
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.plugins import install as I
from installer import plugins as P

logger = logging.getLogger("ai-serve-ui.plugins")
JOBS: Dict[str, Dict[str, Any]] = {}
_procs: Dict[str, subprocess.Popen] = {}
clone: Callable[[str, Path], None] = P._git_clone           # tests put a local copy here
adopt_into: Callable[[str, Path], Dict[str, Any]] = P._adopt_into   # and here a stand-in for the fetch
TAIL_LINES = 20
# a step that lost the network (owner 2026-12-12, on a train) waits for it: probed every NET_POLL_S, given up after
# NET_GIVE_UP_S; at most AUTO_RETRIES automatic new attempts, then "failed" with a button to try again
NET_POLL_S = 20.0
NET_GIVE_UP_S = 2 * 3600.0
AUTO_RETRIES = 5
PROBE_TIMEOUT_S = 8.0


def network_up(urls: List[str]) -> bool:
    """Whether the hosts an install needs answer at all (any HTTP answer counts; only addresses this install fetches
    from anyway: the plugin's repository host, PyPI)."""
    import urllib.error
    import urllib.request
    for url in urls:
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=PROBE_TIMEOUT_S).close()
        except urllib.error.HTTPError:
            continue                    # it answered
        except Exception:               # noqa: BLE001 -- no answer: still offline
            return False
    return True


def _probe_urls(job: Dict[str, Any], step: str) -> List[str]:
    repo = job.get("repo") or ""
    m = re.match(r"^https://([^/]+)/", repo)
    host = f"https://{m.group(1)}/" if m else "https://github.com/"
    return [host] + (["https://pypi.org/simple/"] if step == "setting_up" else [])


def _plugins_dir() -> Path:
    from backend import config
    return Path(config.PLUGINS_DIR)


def _logs_dir() -> Path:
    from backend.config import LOGS_DIR
    return Path(LOGS_DIR)


PROGRESS_EVERY_S = 3.0


def public(job: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    if job.get("state") == "setting_up" and job.get("_progress"):
        out["progress"] = dict(job["_progress"])
    log = job.get("_log")
    if log and os.path.exists(log):
        try:
            with open(log, errors="replace") as f:
                out["output"] = f.read()[-8000:].splitlines()[-TAIL_LINES:]
        except OSError:
            out["output"] = []
    return out


def listing() -> List[Dict[str, Any]]:
    return [public(j) for j in sorted(JOBS.values(), key=lambda j: j["created"], reverse=True)]


def _set(job: Dict[str, Any], state: str, **kw: Any) -> None:
    job["state"] = I.advance(job["state"], state)
    job.update(kw, updated=time.time())


async def start(tg: I.Target) -> Dict[str, Any]:
    if any(j["folder"] == tg.folder and j["state"] not in I.FINAL for j in JOBS.values()):
        raise I.InstallError(409, f"{tg.folder} is being installed already")
    # a folder the plugin had when it still came bundled (plugins/<x>-serve, step A4): it is adopted in place -- its
    # venv, models and data stay -- instead of a second copy next to it
    legacy = tg.source.legacy_folder if tg.source else ""
    old = _plugins_dir() / legacy if legacy and not tg.resume else None
    adopting = bool(old and old.is_dir() and not (old / ".git").exists())
    job = {"id": uuid.uuid4().hex[:12], "folder": legacy if adopting else tg.folder, "repo": tg.url,
           "source": tg.source.id if tg.source else None, "state": "cloning", "plan": None, "error": None,
           "mode": "resume" if tg.resume else ("adopt" if adopting else "clone"),
           "attempt": 1, "network": False, "retryable": False,
           "created": time.time(), "updated": time.time(), "_target": tg, "_auto": 0}
    JOBS[job["id"]] = job
    asyncio.ensure_future(_clone(job))
    return public(job)


async def _clone(job: Dict[str, Any]) -> None:
    tg: I.Target = job["_target"]
    try:
        if job["mode"] == "resume":     # here already: read it again, nothing is fetched
            info = await asyncio.to_thread(P.describe, _plugins_dir() / job["folder"])
            if not tg.url:
                tg = I.Target(tg.folder, await asyncio.to_thread(_origin, _plugins_dir() / job["folder"]),
                              tg.source, tg.setup_args, resume=True)
        elif job["mode"] == "adopt":
            info = await asyncio.to_thread(P.adopt, tg.url, _plugins_dir() / job["folder"], _plugins_dir(), adopt_into)
        else:
            info = await asyncio.to_thread(P.add, tg.url, _plugins_dir(), tg.folder, clone)
    except (P.PluginError, subprocess.CalledProcessError, OSError) as e:
        text = (str(e) or type(e).__name__) + "\n" + str(getattr(e, "stderr", "") or "")
        if getattr(e, "network", False) or I.network_problem(text):
            await _wait_for_network(job, "cloning", text.strip())
            return
        _fail(job, "cloning", str(e) or type(e).__name__, network=False)
        logger.warning(f"Plugin install {tg.folder}: {job['error']}")
        return
    plan = I.plan(tg, info)
    if plan["setup"] is None and job["mode"] == "adopt":     # the owner's own folder from the bundled time
        _set(job, "done", plan=plan)
        logger.info(f"Plugin {tg.folder} adopted (no setup step)")
    else:       # a fresh clone waits for the yes even without setup.sh: its start command is code from the internet
        _set(job, "awaiting_confirmation", plan=plan)
        logger.info(f"Plugin {tg.folder} cloned -- waiting for the owner's yes to run setup.sh")


def _origin(folder: Path) -> str:
    """Where a folder here was cloned from (its git remote), for the plan; "" when it can't tell."""
    try:
        r = subprocess.run(["git", "-C", str(folder), "remote", "get-url", "origin"], capture_output=True, text=True,
                           timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _get(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise I.InstallError(404, f"no install {job_id!r}")
    return job


async def confirm(job_id: str) -> Dict[str, Any]:
    job = _get(job_id)
    setup = job["plan"]["setup"]
    _set(job, "setting_up")
    if setup is None:                   # nothing to set up: the yes alone lets ai-serve start it
        P.mark_set_up(_plugins_dir() / job["folder"])
        _set(job, "done")
        logger.info(f"Plugin {job['folder']} confirmed (no setup step)")
        return public(job)
    _run_setup(job)
    return public(job)


def _run_setup(job: Dict[str, Any]) -> None:
    """setup.sh of the plan the owner said yes to, its output in the log (a new attempt starts a fresh log)."""
    setup = job["plan"]["setup"]
    job_id = job["id"]
    log = _logs_dir() / f"plugin-setup-{job['folder']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    job["_log"] = str(log)
    from installer.steps import find_uv
    uv = find_uv()
    env = I.setup_environment(dict(os.environ), os.path.dirname(uv) if uv else None, attempt=job.get("attempt", 1))
    with open(log, "w") as out:
        proc = subprocess.Popen(setup["command"], cwd=setup["cwd"], env=env, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    _procs[job_id] = proc
    logger.info(f"Plugin {job['folder']}: setup.sh started (pid {proc.pid}), output in {log}")
    _measure(job, proc, Path(setup["cwd"]))
    asyncio.ensure_future(_wait(job, proc))


def _measure(job: Dict[str, Any], proc: subprocess.Popen, folder: Path) -> None:
    """While setup.sh runs: what landed in the plugin's folder and the model caches (installer.steps.Growth), against
    the offer's size when known -- a plugin's setup reports nothing readable (owner 2026-12-08: the video plugin's
    install showed one line for minutes). In a thread every few seconds; public() only reads the last figure."""
    import threading
    from installer.steps import Growth, download_dirs
    size_gb = (job.get("plan") or {}).get("size_gb")
    total = int(size_gb * 1e9) if isinstance(size_gb, (int, float)) and size_gb > 0 else None

    def loop():
        g = Growth(download_dirs(folder))
        while proc.poll() is None:
            done = g.grown()
            job["_progress"] = {"done_mb": round(done / 1e6, 1),
                                "total_mb": round(max(total, done) / 1e6, 1) if total else None, "estimated": True}
            time.sleep(PROGRESS_EVERY_S)
    threading.Thread(target=loop, daemon=True).start()


async def _wait(job: Dict[str, Any], proc: subprocess.Popen) -> None:
    code = await asyncio.to_thread(proc.wait)
    _procs.pop(job["id"], None)
    if job["state"] != "setting_up":        # cancelled meanwhile
        return
    if code == 0:
        P.mark_set_up(_plugins_dir() / job["folder"])
        _set(job, "done")
        logger.info(f"Plugin {job['folder']} set up")
    else:
        error = f"setup.sh ended with {code} -- see logs/plugin-setup-{job['folder']}.log"
        logger.warning(f"Plugin {job['folder']}: setup.sh ended with {code}")
        if I.network_problem(_log_tail(job)):
            await _wait_for_network(job, "setting_up", error)
        else:
            _fail(job, "setting_up", error, network=False)


def _log_tail(job: Dict[str, Any]) -> str:
    try:
        with open(job.get("_log") or "", errors="replace") as f:
            return f.read()[-4000:]
    except OSError:
        return ""


def _fail(job: Dict[str, Any], step: str, error: str, network: bool) -> None:
    job["_failed_in"] = step
    _set(job, "failed", error=error, network=network, retryable=step != "setting_up" or bool(job["plan"]))


async def _wait_for_network(job: Dict[str, Any], step: str, error: str) -> None:
    """The step lost the network: wait for it, then the same step again by itself (the clone, or the setup the owner
    said yes to). Gives up after NET_GIVE_UP_S or AUTO_RETRIES attempts -- "failed", with a button to try again."""
    if job["_auto"] >= AUTO_RETRIES:
        _fail(job, step, error, network=True)
        return
    job["_auto"] += 1
    job["_failed_in"] = step
    _set(job, "waiting_for_network", error=error, network=True)
    logger.info(f"Plugin install {job['folder']}: no network ({step}) -- waiting for it")
    started = time.monotonic()
    while True:
        await asyncio.sleep(NET_POLL_S)
        if job["state"] != "waiting_for_network":          # stopped meanwhile
            return
        if await asyncio.to_thread(network_up, _probe_urls(job, step)):
            break
        if time.monotonic() - started > NET_GIVE_UP_S:
            mins = int(NET_GIVE_UP_S // 60)
            _fail(job, step, f"no network for {mins} min -- {error}", network=True)
            return
    logger.info(f"Plugin install {job['folder']}: network back, {step} again")
    _again(job, step)


def _again(job: Dict[str, Any], step: str) -> None:
    _set(job, step, error=None)
    if step == "cloning":
        asyncio.ensure_future(_clone(job))
    else:
        job["attempt"] = job.get("attempt", 1) + 1
        _run_setup(job)


async def retry(job_id: str) -> Dict[str, Any]:
    """The owner's "Try again" on a failed install: the step that failed, once more (owner 2026-12-12: the dashboard
    showed only the error)."""
    job = _get(job_id)
    if job["state"] != "failed" or not job.get("retryable"):
        raise I.InstallError(409, f"the install is {job['state']}; only a failed one can be tried again")
    job["_auto"] = 0
    _again(job, job.get("_failed_in") or "cloning")
    return public(job)


def decline(job_id: str) -> Dict[str, Any]:
    job = _get(job_id)
    _set(job, "declined", note=f"{job['plan']['folder']} is kept -- delete it, or run its setup.sh later")
    return public(job)


def cancel(job_id: str) -> Dict[str, Any]:
    job = _get(job_id)
    _set(job, "cancelled", note=f"setup.sh stopped; {job['plan']['folder']} is kept as it is")
    proc = _procs.pop(job_id, None)
    if proc and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return public(job)
