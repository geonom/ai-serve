"""The personal assistant for apps: jobs at the `assistant` plugin (capability `assistant`, docs/plugins.md; owner
2026-12-10). POST /v1/assistant/jobs {goal, files?: [{name, data_base64}], confirm_plan?} -> 202 {id}; GET follows it
(job contract: status, message -- also while it waits for a person --, result.text, result.files, result.data); files
only from below the plugin's own job path; cancel. The first `assistant` plugin answers. Tests:
tests/unit/test_assistant_jobs.py."""
import base64
import binascii
import re
from typing import Any, Dict

import httpx
from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import JSONResponse, Response

from backend.plugins import registry
from backend.plugins.contracts import ContractError, normalize_job

router = APIRouter()
_PART = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_GOAL = 20_000
MAX_FILES = 20


def _plugin():
    found = registry.providers("assistant")
    if not found:
        raise HTTPException(status_code=503, detail="no assistant plugin is installed (ai-serve-assistant)")
    return found[0]


def _parse_ref(ref: str):
    plugin_id, sep, job_id = (ref or "").partition(".")
    if not sep or not _PART.match(plugin_id) or not _PART.match(job_id):
        raise HTTPException(status_code=404, detail="no such assistant job")
    p = next((x for x in registry.providers("assistant") if x.id == plugin_id), None)
    if p is None:
        raise HTTPException(status_code=404, detail="no such assistant job")
    return p, job_id


def _check(body: Any) -> Dict[str, Any]:
    if not isinstance(body, dict) or not set(body) <= {"goal", "files", "confirm_plan"}:
        raise HTTPException(status_code=400, detail='expected {"goal": str, "files"?: [{name, data_base64}], '
                                                    '"confirm_plan"?: bool}')
    goal = body.get("goal")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > MAX_GOAL:
        raise HTTPException(status_code=400, detail=f"goal: 1 to {MAX_GOAL} characters")
    files = body.get("files", [])
    if not isinstance(files, list) or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"files: a list of at most {MAX_FILES}")
    for f in files:
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not isinstance(f.get("data_base64"), str):
            raise HTTPException(status_code=400, detail="each file: {name, data_base64}")
        try:
            base64.b64decode(f["data_base64"], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail=f"{f['name']}: data_base64 is not base64")
    if not isinstance(body.get("confirm_plan", False), bool):
        raise HTTPException(status_code=400, detail="confirm_plan: true or false")
    return body


def _plugin_error(r: httpx.Response, what: str) -> HTTPException:
    try:
        detail = r.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    status = r.status_code if r.status_code in (400, 404, 409, 413, 422, 429, 503) else 502
    return HTTPException(status_code=status, detail=detail if isinstance(detail, str)
                         else f"{what}: the assistant answered {r.status_code}")


def _public(ref: str, st: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(st, id=ref)
    if st.get("result"):
        res = dict(st["result"])
        res["files"] = [{"name": f["name"], "type": f["type"], "url": f"/v1/assistant/jobs/{ref}/files/{f['name']}"}
                        for f in res.get("files") or []]
        out["result"] = res
    return out


@router.post("/v1/assistant/jobs", status_code=202,
             summary="Give the personal assistant a job: a goal in words, optionally with files")
async def create_assistant_job(body: Any = Body(..., examples=[{
        "goal": "Summarise the attached report in five points and make a table of its figures",
        "files": [{"name": "report.pdf", "data_base64": "<base64>"}], "confirm_plan": True}])):
    """The assistant plans and works through it step by step with its tools (documents, tables, images, speech, web
    search when switched on ...). `confirm_plan: true` lets a larger plan start without a person looking at it first;
    a tool that asks first still waits for the person's yes (the job's `message` says so). Poll GET
    /v1/assistant/jobs/{id}; `result.text` is the assistant's answer, `result.files` what it made."""
    body = _check(body)
    p = _plugin()
    if not await registry.ensure_running(p, 60.0):
        raise HTTPException(status_code=503, detail=f"the assistant plugin {p.id} is not reachable")
    try:
        r = await registry.call(p, "jobs", method="POST", json=body, timeout=120.0)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"assistant unreachable: {type(e).__name__}")
    if r.status_code not in (200, 202):
        raise _plugin_error(r, "job")
    try:
        jid = r.json().get("id")
    except (ValueError, AttributeError):
        jid = None
    if not isinstance(jid, str) or not _PART.match(jid):
        raise HTTPException(status_code=502, detail="the assistant answered without a valid job id")
    return JSONResponse(status_code=202, content={"id": f"{p.id}.{jid}", "status": "queued"})


async def _status(ref: str):
    p, jid = _parse_ref(ref)
    try:
        r = await registry.call(p, "jobs", suffix=f"/{jid}", timeout=30.0)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"assistant unreachable: {type(e).__name__}")
    if r.status_code != 200:
        raise _plugin_error(r, "job status")
    try:
        st = normalize_job(r.json())
    except (ContractError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"the assistant's job status is not valid: {e}")
    if st["id"] != jid:
        raise HTTPException(status_code=502, detail="the assistant answered for another job")
    return p, jid, st


@router.get("/v1/assistant/jobs/{ref}", summary="An assistant job: status, what it does or waits for, its answer")
async def assistant_job(ref: str):
    _, _, st = await _status(ref)
    return _public(ref, st)


@router.post("/v1/assistant/jobs/{ref}/cancel", summary="Cancel an assistant job")
async def cancel_assistant_job(ref: str):
    p, jid = _parse_ref(ref)
    try:
        r = await registry.call(p, "jobs", method="POST", suffix=f"/{jid}/cancel", timeout=30.0)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"assistant unreachable: {type(e).__name__}")
    if r.status_code != 200:
        raise _plugin_error(r, "cancel")
    try:
        return _public(ref, normalize_job(r.json()))
    except (ContractError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"the assistant's answer is not valid: {e}")


@router.get("/v1/assistant/jobs/{ref}/files/{name}", summary="A file an assistant job made")
async def assistant_job_file(ref: str, name: str):
    p, jid, st = await _status(ref)
    f = next((f for f in (st.get("result") or {}).get("files") or [] if f["name"] == name), None)
    jobs_path = p.provision.endpoints["jobs"]
    if f is None or not f["url"].startswith(f"{jobs_path}/{jid}/"):
        raise HTTPException(status_code=404, detail="no such file")
    try:
        r = await registry.call(p, "jobs", suffix=f["url"][len(jobs_path):], timeout=120.0)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"assistant unreachable: {type(e).__name__}")
    if r.status_code != 200:
        raise _plugin_error(r, "file")
    return Response(content=r.content, media_type=f["type"],
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
