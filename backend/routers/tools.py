"""/v1/tools: the tool hub -- agent tools of `tools` plugins for the assistant, apps and outside agents
(backend/plugins/tools.py, rules backend/plugins/tool_rules.py). /api/tools/policy: the owner switches tools on.
Tests: tests/unit/test_tools_hub.py."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from backend.plugins import tool_rules as R
from backend.plugins import tools as hub
from backend.version import BACKEND_VERSION

router = APIRouter()
STATUS_TOOL = "hub_confirmation_status"


def _person(request: Request) -> str:
    from backend.routers.media import _person as person_of
    return person_of(request)


def _refused(e: R.ToolRefusal) -> HTTPException:
    return HTTPException(status_code=e.status, detail=e.detail)


def _owner_at_home(request: Request) -> None:
    from backend.plugins.install import refusal
    why = refusal(getattr(request.state, "access", None), request.headers)
    if why:
        raise HTTPException(status_code=403, detail=why.replace("installs plugins", "switches tools on")
                            .replace("installing plugins", "switching tools on"))


def _row(e: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": e["id"], "label": e["label"], "description": e["description"], "risk": e["risk"],
            "input_schema": e["input_schema"], "provider": e["plugin"], "available": e["available"],
            "mode": e["mode"], "always_ask": e.get("always_ask", False),
            "personal": e.get("personal", False), "reads": e.get("reads", "")}


@router.get("/v1/tools", summary="Agent tools of the tools plugins, with the owner's mode (off | ask | auto)")
async def list_tools(enabled: bool = False):
    entries, errors = await hub.catalog()
    rows = [_row(e) for e in entries if not enabled or e["mode"] != "off"]
    return {"object": "list", "data": rows, "errors": errors}


@router.post("/v1/tools/call", summary="Run one tool -- at once (auto) or after the person's yes (ask: 202)")
async def call_tool(request: Request, body: Any = Body(...)):
    try:
        name, args = R.parse_call(body)
        out = await hub.call(name, args, _person(request))
    except R.ToolRefusal as e:
        raise _refused(e)
    return JSONResponse(out, status_code=202 if out["status"] == "needs_confirmation" else 200)


@router.get("/v1/tools/confirmations", summary="Calls waiting for this person's yes")
async def pending_confirmations(request: Request):
    import time
    return {"object": "list",
            "data": [c.public() for c in hub.CONFIRMATIONS.pending(_person(request), time.time())]}


@router.get("/v1/tools/confirmations/{cid}", summary="One confirmation: state and, once run, the result")
async def get_confirmation(request: Request, cid: str):
    import time
    try:
        return hub.CONFIRMATIONS.get(cid, _person(request), time.time()).public()
    except R.ToolRefusal as e:
        raise _refused(e)


@router.post("/v1/tools/confirmations/{cid}", summary="The person's answer: {\"allow\": true} runs the stored call once")
async def decide_confirmation(request: Request, cid: str, body: Any = Body(...)):
    if not isinstance(body, dict) or set(body) != {"allow"} or not isinstance(body["allow"], bool):
        raise HTTPException(status_code=400, detail='expected {"allow": true | false}')
    try:
        return await hub.confirm(cid, _person(request), body["allow"])
    except R.ToolRefusal as e:
        raise _refused(e)


@router.get("/v1/tools/files/{plugin}/{fid}",
            summary="A file a tool downloaded (e.g. fetch_file) -- pictures and PDFs only, kept by the plugin an hour")
async def tool_file(plugin: str, fid: str):
    try:
        ctype, data, name = await hub.file(plugin, fid)
    except R.ToolRefusal as e:
        raise _refused(e)
    return Response(data, media_type=ctype, headers={"Content-Disposition": f'attachment; filename="{name}"',
                                                     "X-Content-Type-Options": "nosniff",
                                                     "Content-Security-Policy": "sandbox"})


@router.get("/api/tools/policy", summary="The owner's mode per tool")
async def get_policy(request: Request):
    _owner_at_home(request)
    return hub.load_policy().to_json()


@router.put("/api/tools/policy", summary="Switch tools: {\"tools\": {name: off | ask | auto}} (owner at home)")
async def put_policy(request: Request, body: Any = Body(...)):
    _owner_at_home(request)
    try:
        changes = R.parse_policy_update(body)
        switches = R.parse_policy_switches(body)
        policy = hub.load_policy()
        for name, mode in changes.items():
            policy = policy.with_mode(name, mode)
        if switches:
            from dataclasses import replace
            policy = replace(policy, **switches)
    except R.ToolRefusal as e:
        raise _refused(e)
    hub.save_policy(policy)
    return policy.to_json()


# ---------------------------------------------------------------- MCP for agents

def _rpc(rid: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _rpc_error(rid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _text(data: Any, is_error: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {"content": [{"type": "text", "text": data if isinstance(data, str)
                                        else json.dumps(data, ensure_ascii=False)}], "isError": is_error}
    if isinstance(data, dict):
        out["structuredContent"] = data
    return out


STATUS_TOOL_DEF = {
    "name": STATUS_TOOL, "title": "State of a call waiting for the person's yes",
    "description": "A tool that needs the person's confirmation answers with a confirmation id. The person decides "
                   "in their own page (not through you). Ask this tool for the state: pending, declined, expired, "
                   "done (with the result) or failed.",
    "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"],
                    "additionalProperties": False},
    "annotations": {"readOnlyHint": True, "openWorldHint": False}, "risk": "read"}


async def _mcp_handle(msg: Any, person: str) -> Optional[Dict[str, Any]]:
    import time
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _rpc_error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
    method, rid = msg["method"], msg.get("id")
    if "id" not in msg:
        return None
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if method == "initialize":
        wanted = params.get("protocolVersion")
        return _rpc(rid, {"protocolVersion": wanted if isinstance(wanted, str) else hub.MCP_PROTOCOL,
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": "ai-serve-tools", "version": str(BACKEND_VERSION)},
                          "instructions": "Tools the owner switched on. Some need the person's yes: they answer "
                                          f"with a confirmation id -- check it with {STATUS_TOOL}."})
    if method == "ping":
        return _rpc(rid, {})
    if method == "tools/list":
        entries, _ = await hub.catalog()
        policy = hub.load_policy()
        tools = [{"name": e["id"], "title": e["label"], "description": e["description"],
                  "inputSchema": e["input_schema"], "risk": e["risk"]}
                 for e in entries if e["mode"] != "off" and e["available"] and e["id"] != STATUS_TOOL
                 and R.offered(e, policy, "mcp")]
        return _rpc(rid, {"tools": tools + [STATUS_TOOL_DEF]})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments")
        try:
            if name == STATUS_TOOL:
                cid = (args or {}).get("id") if isinstance(args, dict) else None
                c = hub.CONFIRMATIONS.get(cid, person, time.time()).public()
                return _rpc(rid, _text(c))
            name, args = R.parse_call({"name": name, "arguments": args})
            out = await hub.call(name, args, person, channel="mcp")
        except R.ToolRefusal as e:
            return _rpc(rid, _text(e.detail, is_error=True))
        if out["status"] == "needs_confirmation":
            c = out["confirmation"]
            return _rpc(rid, _text({"status": "needs_confirmation", "confirmation_id": c["id"],
                                    "expires_at": c["expires_at"],
                                    "note": "The person has to say yes in their own page; ask "
                                            f"{STATUS_TOOL} for the outcome."}))
        return _rpc(rid, out["result"])
    return _rpc_error(rid, -32601, f"method not found: {method}")


@router.post("/v1/tools/mcp", summary="MCP server (streamable HTTP) for agents: the tools the owner switched on")
async def tools_mcp(request: Request):
    try:
        msg = await request.json()
    except ValueError:
        return JSONResponse(_rpc_error(None, -32700, "parse error"), status_code=400)
    person = _person(request)
    if isinstance(msg, list):
        out = [r for r in [await _mcp_handle(m, person) for m in msg] if r]
        return JSONResponse(out) if out else Response(status_code=202)
    out = await _mcp_handle(msg, person)
    return JSONResponse(out) if out is not None else Response(status_code=202)


@router.get("/v1/tools/mcp", include_in_schema=False)
async def tools_mcp_stream():
    return Response(status_code=405, headers={"Allow": "POST"})
