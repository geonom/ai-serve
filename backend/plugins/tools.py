"""The tool hub (owner 2026-12-10): the agent tools of every `tools` plugin -- MCP servers over streamable HTTP
(docs/plugins.md) -- in one place, for the assistant, apps and outside agents. The rules (who may run what, when a
person must say yes) are pure in backend/plugins/tool_rules.py; this file talks to the plugins and keeps the
owner's choices (`TOOL_POLICY_FILE`, default tool_policy.json) and the open questions (in memory).
Routes: backend/routers/tools.py. Tests: tests/unit/test_tools_hub.py."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.plugins import registry
from backend.plugins import tool_rules as R
from backend.plugins.coalesce import coalesced
from backend.plugins.contracts import merge_catalogs, normalize_catalog

logger = logging.getLogger("ai-serve-ui.tools")
MCP_PROTOCOL = "2025-06-18"
CATALOG_TTL_S = 30.0
CALL_TIMEOUT_S = 600.0             # a search with page fetches, a test run in a sandbox
LIST_TIMEOUT_S = 30.0
POLICY_FILE = Path(os.environ.get("TOOL_POLICY_FILE", "tool_policy.json"))
CONFIRMATIONS = R.Confirmations()
_cache: Tuple[float, List[Dict[str, Any]], List[str]] = (0.0, [], [])


# ---------------------------------------------------------------- the owner's choices

def load_policy() -> R.ToolPolicy:
    try:
        raw = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return R.ToolPolicy.empty()
    except (OSError, ValueError) as e:
        logger.warning(f"tool policy unreadable ({e}): every tool is off")
        return R.ToolPolicy.empty()
    policy, errors = R.ToolPolicy.parse(raw)
    for e in errors:
        logger.warning(e)
    return policy


def save_policy(policy: R.ToolPolicy) -> None:
    tmp = POLICY_FILE.with_name(POLICY_FILE.name + ".tmp")
    tmp.write_text(json.dumps(policy.to_json(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, POLICY_FILE)


# ---------------------------------------------------------------- MCP client

class McpError(Exception):
    pass


def _parse_answer(r: httpx.Response, rid: int) -> Dict[str, Any]:
    """A JSON-RPC answer, as plain JSON or as server-sent events (streamable HTTP allows both)."""
    if r.status_code >= 400:
        raise McpError(f"answered {r.status_code}")
    messages: List[Any] = []
    if r.headers.get("content-type", "").startswith("text/event-stream"):
        for line in r.text.splitlines():
            if line.startswith("data:"):
                try:
                    messages.append(json.loads(line[5:].strip()))
                except ValueError:
                    continue
    else:
        try:
            body = r.json()
        except ValueError:
            raise McpError("answer is not JSON")
        messages = body if isinstance(body, list) else [body]
    for m in messages:
        if isinstance(m, dict) and m.get("id") == rid:
            if "error" in m:
                err = m["error"] if isinstance(m["error"], dict) else {}
                raise McpError(str(err.get("message") or "error")[:300])
            if isinstance(m.get("result"), dict):
                return m["result"]
    raise McpError("no answer to the request")


# the header naming whose call it is, for plugins that keep each person's things apart; None (the default): plugins
# aren't told. An installation's own additions may set it.
PERSON_HEADER: Optional[str] = None


async def mcp_request(p: registry.Plugin, method: str, params: Dict[str, Any], timeout: float,
                      person: Optional[str] = None) -> Dict[str, Any]:
    """initialize -> notifications/initialized -> the request, in one go (the plugin is on this machine; a fresh
    session per call keeps the gateway free of session state). `person`: whose call it is (PERSON_HEADER; owner
    2026-12-22 -- plugins keep each person's things apart)."""
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
               "MCP-Protocol-Version": MCP_PROTOCOL}
    if person and PERSON_HEADER:
        headers[PERSON_HEADER] = person
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": MCP_PROTOCOL, "capabilities": {},
                       "clientInfo": {"name": "ai-serve-tool-hub", "version": "1"}}}
    try:
        r = await registry.call(p, "mcp", method="POST", json=init, headers=headers, timeout=LIST_TIMEOUT_S)
        _parse_answer(r, 1)
        session = r.headers.get("mcp-session-id")
        if session:
            headers["Mcp-Session-Id"] = session
        await registry.call(p, "mcp", method="POST", headers=headers, timeout=LIST_TIMEOUT_S,
                            json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        r = await registry.call(p, "mcp", method="POST", headers=headers, timeout=timeout,
                                json={"jsonrpc": "2.0", "id": 2, "method": method, "params": params})
        return _parse_answer(r, 2)
    except httpx.HTTPError as e:
        raise McpError(type(e).__name__)


# ---------------------------------------------------------------- catalog

async def _ask_catalog(p: registry.Plugin) -> Tuple[List[Dict[str, Any]], List[str]]:
    if not await registry.ensure_running(p, 60.0):
        return [], [f"{p.id}: not reachable"]
    try:
        result = await mcp_request(p, "tools/list", {}, LIST_TIMEOUT_S)
    except McpError as e:
        return [], [f"{p.id}: tools/list failed ({e})"]
    return normalize_catalog("tools", p.id, result)


@coalesced
async def catalog(fresh: bool = False) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every tool of every tools plugin (first plugin wins a name), each with the owner's `mode`."""
    global _cache
    plugins = registry.providers("tools")
    if not plugins:
        return [], []
    if not fresh and _cache[1] and time.monotonic() - _cache[0] < CATALOG_TTL_S:
        entries, errors = _cache[1], _cache[2]
    else:
        parts, errors = [], []
        # side by side: one plugin that is slow to start (or won't) doesn't hold up the others' tools
        for p, (got, errs) in zip(plugins, await asyncio.gather(*(_ask_catalog(p) for p in plugins))):
            parts.append((p.id, got))
            errors += errs
        entries, clashes = merge_catalogs(parts)
        errors += [f"tool {c['id']}: offered by {c['kept']} and {c['ignored']} -- {c['ignored']}'s is not used"
                   for c in clashes]
        _cache = (time.monotonic(), entries, errors)
    policy = load_policy()
    return [{**e, "mode": R.effective_mode(e, policy.mode(e["id"]))} for e in entries], errors


async def find(name: str) -> Optional[Dict[str, Any]]:
    entries, _ = await catalog()
    return next((e for e in entries if e["id"] == name), None)


# ---------------------------------------------------------------- calls

async def run(tool: Dict[str, Any], arguments: Dict[str, Any], person: Optional[str] = None) -> Dict[str, Any]:
    """One tools/call at the tool's plugin -> the shaped result (failures are results with isError)."""
    p = next((x for x in registry.providers("tools") if x.id == tool["plugin"]), None)
    if p is None or not await registry.ensure_running(p, 60.0):
        return {"content": [{"type": "text", "text": f"{tool['id']}: its plugin isn't reachable"}], "isError": True}
    try:
        result = await mcp_request(p, "tools/call", {"name": tool["id"], "arguments": arguments}, CALL_TIMEOUT_S,
                                   person=person)
    except McpError as e:
        return {"content": [{"type": "text", "text": f"{tool['id']} failed: {e}"}], "isError": True}
    return R.shape_result(result, plugin=p.id)


async def file(plugin_id: str, fid: str) -> Tuple[str, bytes, str]:
    """A file a tool of `plugin_id` downloaded -> (content type, bytes, file name). ToolRefusal: 404 unknown / not
    declared / not there, 502 a type outside FILE_TYPES or too large, 503 the plugin doesn't answer."""
    p = next((x for x in registry.providers("tools") if x.id == plugin_id), None)
    if p is None or "files" not in p.provision.endpoints or not R.file_id_ok(fid):
        raise R.ToolRefusal(404, "no such file")
    if not await registry.ensure_running(p, 30.0):
        raise R.ToolRefusal(503, f"{plugin_id} isn't reachable")
    try:
        r = await registry.call(p, "files", suffix=f"/{fid}", timeout=CALL_TIMEOUT_S)
    except httpx.HTTPError:
        raise R.ToolRefusal(503, f"{plugin_id} isn't reachable")
    if r.status_code == 404:
        raise R.ToolRefusal(404, "no such file (a downloaded file is kept for an hour)")
    ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
    if r.status_code != 200 or ctype not in R.FILE_TYPES or len(r.content) > R.MAX_FILE_BYTES \
            or not R.file_bytes_ok(ctype, r.content):
        raise R.ToolRefusal(502, f"{plugin_id} answered with something that isn't a picture, PDF or office document")
    m = re.search(r'filename="([A-Za-z0-9._ -]{1,100})"', r.headers.get("content-disposition", ""))
    return ctype, r.content, (m.group(1) if m else f"{fid}")


async def call(name: str, arguments: Dict[str, Any], person: str, channel: str = "hub") -> Dict[str, Any]:
    """{"status": "done", "result"} or {"status": "needs_confirmation", "confirmation"}; ToolRefusal otherwise.
    channel: "hub" (/v1/tools/call) or "mcp" (/v1/tools/mcp) -- personal tools only through "mcp" when allowed."""
    tool = await find(name)
    if R.decide(tool, load_policy(), channel) == "confirm":
        c = CONFIRMATIONS.create(tool, arguments, person, time.time(), channel)
        logger.info(f"tool {name}: waiting for {person}'s confirmation {c.id}")
        return {"status": "needs_confirmation", "confirmation": c.public()}
    logger.info(f"tool {name} ({tool['plugin']}) called")
    return {"status": "done", "result": await run(tool, arguments, person)}


async def confirm(cid: str, person: str, allow: bool) -> Dict[str, Any]:
    """The person's answer; a yes runs exactly the stored call, once."""
    c = CONFIRMATIONS.decide(cid, person, allow, time.time())
    if not allow:
        logger.info(f"tool {c.tool}: {person} declined {cid}")
        return c.public()
    tool = await find(c.tool)
    try:
        if tool is None:
            raise R.ToolRefusal(404, "no such tool any more")
        R.decide(tool, load_policy(), c.channel)   # switched off since it was asked: not run
    except R.ToolRefusal as e:
        result = {"content": [{"type": "text", "text": e.detail}], "isError": True}
    else:
        logger.info(f"tool {c.tool} ({tool['plugin']}) called after {person}'s yes ({cid})")
        result = await run(tool, c.arguments, person)
    CONFIRMATIONS.finish(cid, result, time.time())
    return CONFIRMATIONS.get(cid, person, time.time()).public()
