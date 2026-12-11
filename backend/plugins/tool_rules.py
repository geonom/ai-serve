"""The tool hub's rules (pure; tests tests/unit/test_tool_rules.py). The gateway gathers the agent tools of every
`tools` plugin (MCP servers, docs/plugins.md) into one place -- /v1/tools, and /v1/tools/mcp for agents -- so the
assistant, apps and outside agents (Claude Code, ...) can use search, mail, a code sandbox ... (owner 2026-12-10).

Threat model:
- **A model is talked into a harmful call** -- by a web page, a mail, a document it reads (prompt injection). So:
  nothing runs just because a plugin offers it (every tool is `off` until the owner switches it on); a tool that
  reaches the outside or runs code (`external`, `execute`, or no risk given) is switched on as `ask`: each call waits
  for the person's yes. The yes is never reachable through the model's own channel -- the MCP server for agents has
  no "confirm" tool, and a confirmation is decided on its own endpoint, by a person, in a page.
- **The call changes after the yes** -- a confirmation stores a deep copy of the arguments and runs exactly those,
  once; deciding twice is refused.
- **Another person's question** -- a confirmation belongs to the person it was asked for (the person an app names,
  else the owner); for anyone else it doesn't exist (404, not 403 -- nothing to learn from it).
- **Flooding someone with questions** -- at most MAX_PENDING_PER_PERSON open ones per person; they expire.
- **A tool that must never run unasked** (sending mail): its plugin marks it `"confirm": "always"` in tools/list;
  then even the owner's `auto` means `ask`.
- **Huge arguments or answers** -- arguments are capped before they reach a plugin, answers before they reach a
  model; only text content passes (no binary blobs into a context).
- **The owner's own data leaving through an outside model** -- a plugin marks a tool that reads the owner's data
  (mail, notes, files, calendar) `"personal": true`. Agents through the MCP endpoint (channel "mcp": Claude Code and
  the like, whose model usually runs at an outside service) neither see nor run such tools unless the owner switches
  `personal_outside` on. The assistant and apps (/v1/tools/call, channel "hub") use ai-serve's models and get them as
  the owner set each tool. (The hub can't see which model an agent really uses: the split is by the way it comes in.)
- Not covered here, on purpose: code running on this machine as the owner can do what the owner can. The hub
  protects against what models are told, not against local programs.

Who switches tools on: only the owner at home (the router checks that, like installing plugins)."""
from __future__ import annotations

import copy
import json
import re
import secrets
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

MODES = ("off", "ask", "auto")
TOOL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")          # contracts._TOOL_ID
CONFIRMATION_ID = re.compile(r"^[A-Za-z0-9_-]{22,64}$")
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_RESULT_CHARS = 200_000
CONFIRM_TTL_S = 600.0          # an unanswered question lapses after 10 minutes
KEEP_DECIDED_S = 3600.0        # a decided one (and its result) stays readable for an hour
MAX_PENDING_PER_PERSON = 20


class ToolRefusal(ValueError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def enabled_mode(risk: str) -> str:
    """The mode a tool gets when the owner just switches it on: reading and its own data run, the rest asks."""
    return "auto" if risk in ("read", "write") else "ask"


def _check_id(tool_id: Any) -> str:
    if not isinstance(tool_id, str) or not TOOL_ID.match(tool_id):
        raise ToolRefusal(400, f"invalid tool name {tool_id!r}")
    return tool_id


@dataclass(frozen=True)
class ToolPolicy:
    """The owner's choice per tool id: off (default) | ask | auto; and whether personal tools are offered through the
    MCP endpoint too (personal_outside, default off)."""
    modes: Mapping[str, str] = field(default_factory=dict)
    personal_outside: bool = False

    @classmethod
    def empty(cls) -> "ToolPolicy":
        return cls({})

    @classmethod
    def parse(cls, raw: Any) -> Tuple["ToolPolicy", List[str]]:
        """The policy file -> (policy, errors); a broken entry is left off, never switched on."""
        tools = raw.get("tools") if isinstance(raw, dict) else None
        if not isinstance(tools, dict):
            return cls({}), ([] if raw in (None, {}) else ["tool policy: expected {\"tools\": {name: mode}}"])
        modes, errors = {}, []
        for k, v in tools.items():
            if not isinstance(k, str) or not TOOL_ID.match(k):
                errors.append(f"tool policy: invalid tool name {k!r}")
            elif v not in MODES:
                errors.append(f"tool policy: {k}: mode must be one of {', '.join(MODES)}")
            elif v != "off":
                modes[k] = v
        return cls(modes, raw.get("personal_outside") is True), errors

    def mode(self, tool_id: str) -> str:
        return self.modes.get(tool_id, "off")

    def with_mode(self, tool_id: str, mode: str) -> "ToolPolicy":
        _check_id(tool_id)
        if mode not in MODES:
            raise ToolRefusal(400, f"mode must be one of {', '.join(MODES)}")
        modes = {k: v for k, v in self.modes.items() if k != tool_id}
        if mode != "off":
            modes[tool_id] = mode
        return ToolPolicy(modes, self.personal_outside)

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"tools": dict(sorted(self.modes.items()))}
        if self.personal_outside:
            out["personal_outside"] = True
        return out


SWITCHES = ("personal_outside",)


def parse_policy_switches(body: Any) -> Dict[str, bool]:
    """The switches in PUT /api/tools/policy (e.g. {"personal_outside": true}) -> the changes."""
    out = {}
    for k in SWITCHES:
        if isinstance(body, dict) and k in body:
            if not isinstance(body[k], bool):
                raise ToolRefusal(400, f"{k}: true or false")
            out[k] = body[k]
    return out


def parse_policy_update(body: Any) -> Dict[str, str]:
    """PUT /api/tools/policy {"tools": {name: mode}, "personal_outside"?: bool} -> the tool changes (only the named
    tools change; the switches: parse_policy_switches)."""
    if not isinstance(body, dict) or not body or not set(body) <= {"tools", *SWITCHES}:
        raise ToolRefusal(400, 'expected {"tools": {name: "off" | "ask" | "auto"}}')
    if "tools" not in body:
        return {}
    if not isinstance(body["tools"], dict) or not body["tools"]:
        raise ToolRefusal(400, 'expected {"tools": {name: "off" | "ask" | "auto"}}')
    out = {}
    for k, v in body["tools"].items():
        _check_id(k)
        if v not in MODES:
            raise ToolRefusal(400, f"{k}: mode must be one of {', '.join(MODES)}")
        out[k] = v
    return out


def effective_mode(tool: Mapping[str, Any], mode: str) -> str:
    """A tool whose plugin says it always asks (e.g. sending mail) never runs on its own, whatever the owner set."""
    return "ask" if mode == "auto" and tool.get("always_ask") else mode


def offered(tool: Mapping[str, Any], policy: ToolPolicy, channel: str = "hub") -> bool:
    """Whether a tool is offered on this way in at all: personal tools not through "mcp" unless the owner allows it."""
    return not (channel == "mcp" and tool.get("personal") and not policy.personal_outside)


def decide(tool: Optional[Mapping[str, Any]], policy: ToolPolicy, channel: str = "hub") -> str:
    """"call" (run it now) or "confirm" (ask the person first); ToolRefusal when it may not run at all."""
    if tool is None:
        raise ToolRefusal(404, "no such tool (GET /v1/tools lists them)")
    if not offered(tool, policy, channel):
        raise ToolRefusal(403, f"{tool['id']} reads the owner's personal data and isn't offered to agents through MCP "
                               "-- the owner can allow it (Access & API -> Tools for agents)")
    mode = effective_mode(tool, policy.mode(tool["id"]))
    if mode == "off":
        raise ToolRefusal(403, f"{tool['id']} is switched off -- the owner switches tools on in the dashboard "
                               "(Access & API -> Tools)")
    if not tool.get("available", True):
        raise ToolRefusal(503, f"{tool['id']}: its plugin isn't reachable right now")
    return "confirm" if mode == "ask" else "call"


def check_arguments(args: Any) -> Dict[str, Any]:
    if args is None:
        return {}
    if not isinstance(args, dict):
        raise ToolRefusal(400, "arguments must be an object")
    size = len(json.dumps(args, ensure_ascii=False).encode())
    if size > MAX_ARGUMENT_BYTES:
        raise ToolRefusal(413, f"arguments too large ({size} bytes, at most {MAX_ARGUMENT_BYTES})")
    return args


def parse_call(body: Any) -> Tuple[str, Dict[str, Any]]:
    """POST /v1/tools/call {"name", "arguments"?}."""
    if not isinstance(body, dict) or not set(body) <= {"name", "arguments"} or "name" not in body:
        raise ToolRefusal(400, 'expected {"name": <tool>, "arguments": {...}}')
    return _check_id(body["name"]), check_arguments(body.get("arguments"))


def _cut(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + f"\n[... cut: {len(text) - MAX_RESULT_CHARS} more characters]"


# a file a tool fetched (its plugin's optional `files` endpoint): the result names it by a plain random id, the bytes
# come from GET /v1/tools/files/<plugin>/<id> -- only these types, so the gateway never serves a page or a script.
# Office documents since 2026-12-11 (owner: "Office-Dateien erlauben, auch pptx"): Word, Excel, PowerPoint and their
# OpenDocument kin -- all ZIP containers; ODF files can hold macros, which nothing here runs.
OFFICE_TYPES = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",       # .docx
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",             # .xlsx
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",     # .pptx
    "application/vnd.oasis.opendocument.text",                                       # .odt
    "application/vnd.oasis.opendocument.spreadsheet",                                # .ods
    "application/vnd.oasis.opendocument.presentation",                               # .odp
)
FILE_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp", "application/pdf") + OFFICE_TYPES
_MAGIC = {"image/jpeg": (b"\xff\xd8\xff",), "image/png": (b"\x89PNG\r\n\x1a\n",), "image/gif": (b"GIF87a", b"GIF89a"),
          "application/pdf": (b"%PDF-",), **{t: (b"PK\x03\x04",) for t in OFFICE_TYPES}}


def file_bytes_ok(ctype: str, data: bytes) -> bool:
    """The bytes are what the type says (a plugin can't pass a page off as a document)."""
    if ctype == "image/webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return ctype in _MAGIC and data.startswith(_MAGIC[ctype])
MAX_FILE_BYTES = 25 * 1024 * 1024
_FILE_ID = re.compile(r"[A-Za-z0-9_-]{20,64}")


def file_id_ok(fid: Any) -> bool:
    return isinstance(fid, str) and _FILE_ID.fullmatch(fid) is not None


def shape_result(raw: Any, plugin: Optional[str] = None) -> Dict[str, Any]:
    """A plugin's tools/call result -> what callers get: text content only, capped; structuredContent when small.
    A `file: {id}` in structuredContent gets the address the caller fetches it at (only a plain id)."""
    if not isinstance(raw, dict):
        return {"content": [], "isError": True}
    content = [{"type": "text", "text": _cut(c["text"])} for c in raw.get("content") or []
               if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)]
    out: Dict[str, Any] = {"content": content}
    sc = raw.get("structuredContent")
    if isinstance(sc, dict) and len(json.dumps(sc, ensure_ascii=False)) <= MAX_RESULT_CHARS:
        f = sc.get("file")
        if plugin and isinstance(f, dict) and file_id_ok(f.get("id")):
            sc = {**sc, "file": {**f, "url": f"/v1/tools/files/{plugin}/{f['id']}"}}
        out["structuredContent"] = sc
    out["isError"] = raw.get("isError") is True
    return out


# ---------------------------------------------------------------- confirmations

@dataclass(frozen=True)
class Confirmation:
    id: str
    tool: str
    plugin: str
    risk: str
    arguments: Dict[str, Any]
    person: str
    created_at: float
    expires_at: float
    state: str = "pending"            # pending | allowed | declined | expired | done | failed
    decided_at: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    channel: str = "hub"              # the way the call came in: decided again by it after the yes

    def public(self) -> Dict[str, Any]:
        out = {"id": self.id, "tool": self.tool, "plugin": self.plugin, "risk": self.risk,
               "arguments": copy.deepcopy(self.arguments), "state": self.state, "created_at": self.created_at,
               "expires_at": self.expires_at}
        if self.result is not None:
            out["result"] = self.result
        return out


class Confirmations:
    """Open questions "may this call run?" -- in memory (a gateway restart forgets them: ask again)."""

    def __init__(self, new_id: Callable[[], str] = lambda: secrets.token_urlsafe(18)):
        self._new_id = new_id
        self._all: Dict[str, Confirmation] = {}

    def _tidy(self, now: float) -> None:
        for cid, c in list(self._all.items()):
            if c.state == "pending" and now > c.expires_at:
                self._all[cid] = c = replace(c, state="expired", decided_at=c.expires_at)
            if c.state != "pending" and now > (c.decided_at or c.created_at) + KEEP_DECIDED_S:
                del self._all[cid]

    def create(self, tool: Mapping[str, Any], arguments: Dict[str, Any], person: str, now: float,
               channel: str = "hub") -> Confirmation:
        self._tidy(now)
        if sum(1 for c in self._all.values() if c.person == person and c.state == "pending") >= MAX_PENDING_PER_PERSON:
            raise ToolRefusal(429, "too many open confirmations -- answer or let some lapse first")
        cid = self._new_id()
        if not CONFIRMATION_ID.match(cid) or cid in self._all:
            raise RuntimeError("bad confirmation id")
        c = Confirmation(id=cid, tool=tool["id"], plugin=tool.get("plugin", ""), risk=tool.get("risk", "execute"),
                         arguments=copy.deepcopy(arguments), person=person, created_at=now,
                         expires_at=now + CONFIRM_TTL_S, channel=channel)
        self._all[cid] = c
        return c

    def _mine(self, cid: str, person: str) -> Confirmation:
        c = self._all.get(cid) if isinstance(cid, str) else None
        if c is None or c.person != person:
            raise ToolRefusal(404, "no such confirmation")
        return c

    def get(self, cid: str, person: str, now: float) -> Confirmation:
        self._tidy(now)
        return self._mine(cid, person)

    def pending(self, person: str, now: float) -> List[Confirmation]:
        self._tidy(now)
        return sorted((c for c in self._all.values() if c.person == person and c.state == "pending"),
                      key=lambda c: c.created_at)

    def decide(self, cid: str, person: str, allow: bool, now: float) -> Confirmation:
        """The person's yes or no; a yes returns the call to run (exactly once)."""
        self._tidy(now)
        c = self._mine(cid, person)
        if c.state == "expired":
            raise ToolRefusal(410, "this confirmation lapsed -- the call has to be asked again")
        if c.state != "pending":
            raise ToolRefusal(409, f"already decided ({c.state})")
        c = replace(c, state="allowed" if allow else "declined", decided_at=now)
        self._all[cid] = c
        return replace(c, arguments=copy.deepcopy(c.arguments))

    def finish(self, cid: str, result: Dict[str, Any], now: float) -> None:
        c = self._all.get(cid)
        if c is not None and c.state == "allowed":
            self._all[cid] = replace(c, state="failed" if result.get("isError") else "done", result=result,
                                     decided_at=now)
