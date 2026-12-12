"""Plugins in the dashboard (docs/plugins.md): which apps provide what, what they hold, and freeing it by hand.
Release goes to the plugin's own `release` endpoint (busy -> 409 unless force). Tests: tests/unit/test_plugins_api.py."""
from typing import Any, Dict, Optional

import asyncio

import httpx
from fastapi import APIRouter, Body, HTTPException, Request

from backend.plugins import external, llm, registry
from backend.plugins.contracts import ContractError, normalize_install
import re

router = APIRouter(tags=["plugins"])


def _sources():
    """(sources, errors): the official installable plugins plus the owner's plugin_sources.json."""
    import json
    from backend import config
    from backend.plugins import sources
    try:
        with open(config.PLUGIN_SOURCES_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = None
    except (OSError, ValueError) as e:
        srcs, errors = sources.load(None)
        return srcs, [f"plugin_sources.json: {e}"] + errors
    return sources.load(data)


@router.get("/api/plugins/available", summary="Plugins ai-serve can install, and whether each is installed")
async def available_plugins():
    """The list a click may install from (backend/plugins/sources.py): official plugins and the owner's own entries
    in plugin_sources.json; state installed | not_set_up | missing | unsupported | unpublished. Plugins added by a git URL or
    dropped in as a folder work without being listed here."""
    import sys
    from backend.plugins import sources
    srcs, errors = _sources()
    manifests = registry._manifests()
    from installer.plugins import is_set_up
    installed = {m.id for m in manifests}
    not_set_up = {m.id for m in manifests if getattr(m, "project_dir", None) and not is_set_up(m.project_dir)}
    # what is there at all -- also through plugins not in the list (added by URL, dropped in): a page then suggests
    # nothing for that ability (the Playground, step B4)
    present = sorted({c for m in manifests for c in (getattr(m, "provides", None) or {})})
    import platform as _platform
    import shutil as _shutil
    kind = sources.machine_kind(sys.platform, _platform.machine(), bool(_shutil.which("nvidia-smi")))
    rows = sources.listing(srcs, installed, sys.platform, not_set_up, machine=kind)
    # a folder waiting for the owner's yes is set up from here later ({"folder"} / {"id"} on POST /api/plugins/add)
    waiting = _waiting()
    by_mid = {mid: f for f, mid in waiting.items()}
    for r in rows:
        if r.get("state") == "not_set_up" and r.get("manifest_id") in by_mid:
            r["folder"] = by_mid[r["manifest_id"]]
    listed = {s.manifest_id for s in srcs}
    for f, mid in sorted(waiting.items()):          # added by URL, not in the list
        if mid in listed:
            continue
        m = next(x for x in manifests if x.id == mid)
        rows.append({"id": None, "folder": f, "name": m.name, "description": m.description or "", "here": "",
                     "capabilities": sorted(getattr(m, "provides", None) or {}), "state": "not_set_up",
                     "official": False, "size_gb": None, "license": "", "manifest_id": mid, "version": None})
    # each installed plugin's version: the state of its repository (backend/release.py; git, cached)
    from backend import release
    folders = {m.id: getattr(m, "project_dir", None) for m in manifests}

    def versions():
        for r in rows:
            d = folders.get(r.get("manifest_id")) if r.get("state") in ("installed", "not_set_up") else None
            r["version"] = release.folder_version(d) if d else None
    await asyncio.to_thread(versions)
    return {"plugins": rows, "errors": errors, "capabilities_present": present}


def _waiting() -> Dict[str, str]:
    """Folder name -> manifest id of the plugins cloned into PLUGINS_DIR but not set up (install.waiting_folders)."""
    from backend import config
    from backend.plugins.install import waiting_folders
    from installer.plugins import is_set_up
    rows = [(m.id, str(m.project_dir), is_set_up(m.project_dir)) for m in registry._manifests()
            if getattr(m, "project_dir", None)]
    return waiting_folders(rows, config.PLUGINS_DIR)


def _owner_at_home(request: Request) -> None:
    from backend.plugins.install import refusal
    why = refusal(getattr(request.state, "access", None), request.headers)
    if why:
        raise HTTPException(status_code=403, detail=why)


def _install_error(e) -> HTTPException:
    return HTTPException(status_code=e.status, detail=e.detail)


@router.post("/api/plugins/add", status_code=202,
             summary="Install a plugin: clone and check it, then wait for a yes before its setup.sh runs")
async def add_plugin(request: Request, body: Any = Body(...)):
    """{"id": "<from /api/plugins/available>"} or {"url": "<git URL>", "name"?: "<folder>"}, or {"folder": "<name>"}
    for a plugin folder here that waits to be set up (declined or not confirmed before) -- the owner at home
    only (backend/plugins/install.py). Answers the job; it is `awaiting_confirmation` with a `plan` once cloned,
    then POST /api/plugins/add/{job}/confirm runs setup.sh (or .../decline). Nothing runs before the yes."""
    import sys
    from backend.plugins import install, install_jobs
    _owner_at_home(request)
    srcs, _ = _sources()
    try:
        tg = (install.resume_target(body, _waiting(), srcs)
              or install.target(body, srcs, {m.id for m in registry._manifests()}, sys.platform))
        return await install_jobs.start(tg)
    except install.InstallError as e:
        raise _install_error(e)


@router.get("/api/plugins/add", summary="Plugin installs of this run of the gateway")
async def plugin_installs():
    from backend.plugins import install_jobs
    return {"jobs": install_jobs.listing()}


@router.get("/api/plugins/add/{job_id}", summary="One plugin install: state, plan, setup output")
async def plugin_install(job_id: str):
    from backend.plugins import install, install_jobs
    try:
        return install_jobs.public(install_jobs._get(job_id))
    except install.InstallError as e:
        raise _install_error(e)


@router.post("/api/plugins/add/{job_id}/{action}", summary="confirm (run setup.sh), decline, cancel a setup, or retry a failed one")
async def plugin_install_action(request: Request, job_id: str, action: str):
    from backend.plugins import install, install_jobs
    _owner_at_home(request)
    try:
        if action == "confirm":
            return await install_jobs.confirm(job_id)
        if action == "decline":
            return install_jobs.decline(job_id)
        if action == "cancel":
            return install_jobs.cancel(job_id)
        if action == "retry":
            return await install_jobs.retry(job_id)
    except install.InstallError as e:
        raise _install_error(e)
    raise HTTPException(status_code=404, detail="confirm, decline, cancel or retry")


@router.get("/api/plugins", summary="Plugins: capabilities, GPU use, status")
async def list_plugins():
    out = []
    seen = set()
    for m in registry._manifests():
        provides = getattr(m, "provides", None) or {}
        if not provides or m.id in seen:
            continue
        seen.add(m.id)
        p = registry.Plugin(m.id, m.name, m.port, next(iter(provides.values())), m)
        st = await registry.status(p) if any("status" in v.endpoints for v in provides.values()) else None
        out.append({"id": m.id, "name": m.name, "port": m.port,
                    "capabilities": {c: {"gpu": v.gpu, "endpoints": sorted(v.endpoints)} for c, v in provides.items()},
                    "running": st is not None, "status": st})
    return {"plugins": sorted(out, key=lambda x: x["id"])}


@router.post("/api/plugins/{plugin_id}/release", summary="Free what a plugin holds (one worker, or everything)")
async def release_plugin(plugin_id: str, worker: Optional[str] = None, force: bool = False):
    try:
        return await registry.release(f"{plugin_id}:{worker}" if worker else plugin_id, force=force)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no GPU plugin {plugin_id!r} with a release endpoint")
    except PermissionError as e:
        raise HTTPException(status_code=409, detail=f"{e} -- retry later or pass force=true")
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


# ------------------------------------------------------------------ downloads plugins offer (models, engines)
# Owner only: the dashboard access policy lets only this machine and the owner's devices reach /api/ (the Playground
# passes these on only for its owner). The request names an item id; the plugin decides which files.

_ITEM_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def _installers():
    seen, out = set(), []
    for m in registry._manifests():
        for cap, prov in sorted((getattr(m, "provides", None) or {}).items()):
            if "install" in prov.endpoints and m.id not in seen:
                seen.add(m.id)
                out.append(registry.Plugin(m.id, m.name, m.port, prov, m))
    return out


def _capability(p) -> Optional[str]:
    return next((c for c, prov in (getattr(p.manifest, "provides", None) or {}).items() if prov is p.provision), None)


def start_problem(p) -> str:
    """Why a plugin isn't running, in one line: still starting, or the last error its log shows."""
    from backend.routers import services as svc
    if not registry.set_up(p):
        return "not set up (not confirmed, or its setup.sh didn't run through) -- set it up under Apps & Services, Plugins"
    proc = svc._launched.get(p.id)
    if proc is not None and proc.poll() is None:
        return "still starting -- try again in a moment"
    try:
        with open(svc._log_path(p.id), encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f.read().splitlines()[-40:] if l.strip()]
    except OSError:
        lines = []
    errs = [l for l in lines if "error" in l.lower() or "exception" in l.lower() or "failed" in l.lower()]
    return (errs or lines or ["it didn't start in time"])[-1][:240]


def _any_plugin(plugin_id: str):
    for m in registry._manifests():
        for cap, prov in sorted((getattr(m, "provides", None) or {}).items()):
            if m.id == plugin_id:
                return registry.Plugin(m.id, m.name, m.port, prov, m)
    return None


@router.post("/api/plugins/{plugin_id}/start", summary="Start a plugin that isn't running (only plugins, not apps)")
async def start_plugin(plugin_id: str):
    p = _any_plugin(plugin_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"no plugin {plugin_id!r}")
    # a first start may build the plugin's own environment (uv venv + requirements) -- give it time
    if await registry.ensure_running(p, 180.0):
        return {"plugin": p.id, "running": True}
    raise HTTPException(status_code=503, detail=f"{p.name} didn't start: {start_problem(p)}")


# ------------------------------------------------------------------ settings, one format for every plugin
# (backend/plugins/settings.py; owner 2026-12-11). Reading and changing: the owner at home only -- settings can name
# folders and accounts.

async def _settings_target(request: Request, plugin_id: str):
    _owner_at_home(request)
    p = _any_plugin(plugin_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"no plugin {plugin_id!r}")
    st = await registry.status(p)
    if st is None:
        raise HTTPException(status_code=503, detail=f"{p.name} is not running -- start it to change its settings")
    if not st.get("settings"):
        raise HTTPException(status_code=404, detail=f"{p.name} has no settings")
    return p, st["settings"]


async def _settings_fields(p, path) -> Dict[str, Any]:
    from backend.plugins import settings as S
    try:
        r = await registry.settings_call(p, path)
        raw = r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        raw = None
    if raw is None:
        raise HTTPException(status_code=502, detail=f"{p.name} didn't answer with its settings")
    return S.normalize(raw)


@router.get("/api/plugins/{plugin_id}/settings", summary="A plugin's settings (fields, values; secrets only as set/not set)")
async def get_plugin_settings(plugin_id: str, request: Request):
    p, path = await _settings_target(request, plugin_id)
    return {"plugin": p.id, "name": p.name, **await _settings_fields(p, path)}


@router.put("/api/plugins/{plugin_id}/settings",
            summary='Change a plugin\'s settings: {"values": {key: value}} (only its own fields; an empty secret keeps it)')
async def put_plugin_settings(plugin_id: str, request: Request, body: Any = Body(...)):
    from backend.plugins import settings as S
    p, path = await _settings_target(request, plugin_id)
    current = await _settings_fields(p, path)
    try:
        values = S.parse_update(current["fields"], body)
    except S.SettingsRefused as e:
        raise HTTPException(status_code=400, detail={"errors": e.errors})
    try:
        r = await registry.settings_call(p, path, method="PUT", json={"values": values}, timeout=60.0)
        raw = r.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(status_code=502, detail=f"{p.name} didn't answer")
    if r.status_code == 400:
        raise HTTPException(status_code=400, detail={"errors": S.plugin_errors(current["fields"], raw)
                                                     or {"values": f"{p.name} refused the change"},
                                                     "errors_i18n": S.plugin_errors_i18n(current["fields"], raw)})
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"{p.name} answered {r.status_code}")
    return {"plugin": p.id, "name": p.name, **S.normalize(raw)}


@router.get("/api/plugins/installs", summary="What the plugins can download (models, engines) and how far it got")
async def list_installs():
    """Also `down`: plugins with downloads that aren't running, with the reason -- a page can offer to start them
    (POST /api/plugins/{id}/start) instead of leaving their downloads out silently."""
    items, errors, down = [], [], []
    for p in _installers():
        if not await registry.ensure_running(p):
            reason = start_problem(p)
            errors.append(f"{p.id}: not running ({reason})")
            down.append({"plugin": p.id, "plugin_name": p.name, "capability": _capability(p), "reason": reason})
            continue
        try:
            r = await registry.call(p, "install", timeout=15.0)
            got, errs = normalize_install(r.json() if r.status_code == 200 else None)
        except (httpx.HTTPError, ValueError) as e:
            got, errs = [], [f"unreachable ({type(e).__name__})"]
        cap = next((c for c, prov in (getattr(p.manifest, "provides", None) or {}).items() if prov is p.provision), None)
        items += [{**i, "plugin": p.id, "plugin_name": p.name, "capability": cap} for i in got]
        errors += [f"{p.id}: {e}" for e in errs]
    # the free disk where plugins (and their models) live: a page shows it beside the size of the models ticked
    free_mb = None
    try:
        import shutil
        from backend import config
        free_mb = shutil.disk_usage(config.PLUGINS_DIR or ".").free // (1 << 20)
    except (OSError, AttributeError):
        pass
    return {"items": items, "errors": errors, "down": down, "free_mb": free_mb}


@router.post("/api/plugins/{plugin_id}/install", status_code=202, summary="Start downloading one item a plugin offers")
async def start_install(plugin_id: str, body: Any = Body(...)):
    if not isinstance(body, dict) or set(body) != {"id"} or not isinstance(body["id"], str) or not _ITEM_ID.match(body["id"]):
        raise HTTPException(status_code=400, detail='send {"id": "<item id from GET /api/plugins/installs>"} and nothing else')
    p = next((x for x in _installers() if x.id == plugin_id), None)
    if p is None:
        raise HTTPException(status_code=404, detail=f"no plugin {plugin_id!r} that offers downloads")
    if not await registry.ensure_running(p):
        raise HTTPException(status_code=503, detail=f"{p.name} isn't running")
    try:
        r = await registry.call(p, "install", "POST", timeout=30.0, json={"id": body["id"]})
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"{p.name} unreachable ({type(e).__name__})")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = None
        raise HTTPException(status_code=r.status_code if r.status_code in (400, 404, 409, 507) else 502,
                            detail=str(detail or f"{p.name} answered {r.status_code}")[:300])
    got, _ = normalize_install({"items": [r.json()]} if r.headers.get("content-type", "").startswith("application/json") else None)
    return got[0] if got else {"id": body["id"], "state": "downloading"}


# ------------------------------------------------------------------ external model servers (Ollama, LM Studio ...)

async def _models_at(server) -> Optional[int]:
    """How many models a standard OpenAI server lists right now (None: it doesn't answer)."""
    p = registry.Plugin(server.id, server.name, server.port, server.provision, server)
    try:
        r = await registry.call(p, "openai", suffix="/models", timeout=2.0)
        data = r.json().get("data") if r.status_code == 200 else None
        return len(data) if isinstance(data, list) else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None


@router.get("/api/model-servers", summary="Standard OpenAI-compatible servers added by port, and ones found running")
async def list_model_servers():
    servers, errors = external.load(external.FILE)
    out = []
    for s in servers:
        n = await _models_at(s)
        out.append({**s.to_dict(), "running": n is not None, "models": n or 0})
    added = {s.port for s in servers} | {s.id for s in servers}
    apps = {m.port for m in registry._manifests()}
    detected = []
    for k in external.KNOWN:
        if k.port in added or k.id in added or k.port in apps:
            continue
        n = await _models_at(k)
        if n is not None:
            detected.append({**k.to_dict(), "models": n})
    return {"servers": out, "detected": detected, "errors": errors}


@router.put("/api/model-servers/{server_id}", summary="Add or change a standard OpenAI-compatible server (loopback port)")
async def put_model_server(server_id: str, body: Dict[str, Any] = Body(...)):
    servers, _ = external.load(external.FILE)
    try:
        new = external.merged(servers, {**body, "id": server_id})
    except ContractError as e:
        raise HTTPException(status_code=400, detail=str(e))
    external.save(external.FILE, new)
    llm.invalidate()
    return {"server": next(s.to_dict() for s in new if s.id == server_id)}


@router.delete("/api/model-servers/{server_id}", summary="Remove a server (it keeps running; ai-serve just stops using it)")
async def delete_model_server(server_id: str):
    servers, _ = external.load(external.FILE)
    if not any(s.id == server_id for s in servers):
        raise HTTPException(status_code=404, detail="no such server")
    external.save(external.FILE, [s for s in servers if s.id != server_id])
    llm.invalidate()
    return {"removed": server_id}
