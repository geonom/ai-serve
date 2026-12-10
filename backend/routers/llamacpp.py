"""Several llama.cpp versions on this machine (owner 2026-12-10): the list with the default, the owner's per-model
choices, the model x version table (loads / doesn't + why, speeds per card, probe results), the newest release as a
hint, installing it and probing a model on a version by a click. Rules: backend/llamacpp_runtimes.py; I/O:
backend/llamacpp_service.py; tests tests/unit/test_llamacpp_api.py.

Every change is an owner action (backend/access/policy.py OWNER_ACTIONS: only from the dashboard itself, never from
another local page); adding a folder and installing a release bring a new program the gateway will run, so they are
for the owner at home only, like installing a plugin (backend/plugins/install.py `refusal`)."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, HTTPException, Request

from backend import llamacpp_runtimes as L
from backend import llamacpp_service as S

router = APIRouter()


def _owner_at_home(request: Request) -> None:
    from backend.plugins.install import OWNER_AT_HOME, DELEGATED_HEADERS
    lower = {k.lower() for k in request.headers}
    if any(h in lower for h in DELEGATED_HEADERS) or getattr(request.state, "access", None) not in OWNER_AT_HOME:
        raise HTTPException(status_code=403, detail="only the owner adds llama.cpp versions -- from this machine or "
                                                    "their own devices, not with an API key")


def _body(body: Any, allowed: Dict[str, type], required: tuple = ()) -> Dict[str, Any]:
    if not isinstance(body, dict) or not set(body) <= set(allowed):
        raise HTTPException(status_code=400, detail=f"send a JSON object with {', '.join(sorted(allowed))}")
    for k, t in allowed.items():
        v = body.get(k)
        if (k in required and v is None) or (v is not None and not isinstance(v, t)):
            raise HTTPException(status_code=400, detail=f"{k} must be a {t.__name__}" + (
                "" if k in required else " or null"))
    return body


def _runtime_row(r: L.Runtime, default: Optional[str]) -> Dict[str, Any]:
    return {"id": r.id, "label": r.label, "build": r.build, "commit": r.commit, "path": r.path, "folder": r.folder,
            "source": r.source, "backend": r.backend, "available": r.available, "default": r.id == default}


def _local_models() -> List[Dict[str, str]]:
    from backend.model_manager import _model_files
    return sorted(_model_files(), key=lambda m: m["name"].lower())


def _model_path(name: str) -> str:
    """A model file of this machine by its name (as the table lists it) -- never a free path."""
    for m in _local_models():
        if m["name"] == name:
            return m["path"]
    raise HTTPException(status_code=404, detail=f"No model {name!r} on this machine")


async def _gpu_names() -> None:
    try:
        from backend.model_manager import fetch_gpu_status
        gpus = (await fetch_gpu_status()).get("gpus") or []
        S.RUNTIMES.gpu_names = {g["index"]: g.get("name") or f"GPU {g['index']}" for g in gpus}
    except Exception:
        pass


@router.get("/api/llamacpp", summary="llama.cpp versions on this machine, the newest release, and which models run "
                                     "with which version")
async def overview():
    svc = S.RUNTIMES
    rts = await svc.refresh()
    await _gpu_names()
    models = await asyncio.to_thread(_local_models)

    def rows():
        svc.harvest_all()               # the speeds of runs since the last look
        return svc.table(models), svc.suggestions()
    table, suggestions = await asyncio.to_thread(rows)
    default = svc.default_id()
    return {
        "default": default,
        "runtimes": [_runtime_row(r, default) for r in rts],
        "problems": svc.problems,
        "suggestions": suggestions,
        "release": svc.release_hint(),
        "install": svc.install_job,
        "probe": svc.probe_job,
        "models": table,
    }


@router.post("/api/llamacpp/runtimes", summary="Add an own llama.cpp build by its folder (<folder>/build/bin/llama-server)")
async def add_runtime(request: Request, body: Any = Body(...)):
    _owner_at_home(request)
    b = _body(body, {"folder": str}, ("folder",))
    try:
        r = await asyncio.to_thread(S.RUNTIMES.register, b["folder"])
    except L.RuntimeRefused as e:
        raise HTTPException(status_code=400, detail=str(e))
    await S.RUNTIMES.refresh()
    r = S.RUNTIMES.get(r.id) or r
    return _runtime_row(r, S.RUNTIMES.default_id())


@router.delete("/api/llamacpp/runtimes/{rid}", summary="Take a version off the list (its files stay)")
async def remove_runtime(rid: str):
    try:
        S.RUNTIMES.remove(rid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No llama.cpp version {rid!r}")
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"removed": rid, "files": "kept"}


@router.put("/api/llamacpp/default", summary="The version every model uses unless chosen otherwise")
async def set_default(body: Any = Body(...)):
    b = _body(body, {"runtime": str})
    try:
        S.RUNTIMES.set_default(b.get("runtime"))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No llama.cpp version {b.get('runtime')!r}")
    from backend import model_manager as mm
    mm._llamacpp_version_cache.pop(S.RUNTIMES.default_binary(), None)
    return {"default": S.RUNTIMES.default_id()}


@router.put("/api/llamacpp/pins", summary="The owner's version for one model (null: automatic again)")
async def set_pin(body: Any = Body(...)):
    b = _body(body, {"model": str, "runtime": str}, ("model",))
    await asyncio.to_thread(_model_path, b["model"])
    try:
        S.RUNTIMES.set_pin(b["model"], b.get("runtime"))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No llama.cpp version {b.get('runtime')!r}")
    return {"model": b["model"], "runtime": b.get("runtime")}


@router.post("/api/llamacpp/install", status_code=202,
             summary="Install the newest llama.cpp release fitting this machine into runtimes/ (sha256-checked)")
async def install(request: Request):
    _owner_at_home(request)
    try:
        return S.RUNTIMES.start_install()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/api/llamacpp/probe", status_code=202,
             summary="Load a model with a version, ask the capital of Bulgaria, ~100 words of prose, a picture "
                     "question when it sees, unload; the result goes into the table")
async def start_probe(body: Any = Body(...)):
    b = _body(body, {"model": str, "runtime": str}, ("model", "runtime"))
    path = await asyncio.to_thread(_model_path, b["model"])
    try:
        return S.RUNTIMES.start_probe(path, b["runtime"])
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No llama.cpp version {b['runtime']!r}")
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
