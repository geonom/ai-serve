"""Anthropic /v1/messages and OpenAI /v1/responses on the gateway (2026-12-03). Pure rules; the routes are in
backend/routers/llm_formats.py, tests tests/unit/test_llm_formats.py.

llama-server (b12818) speaks both formats itself (server-chat.cpp converts them to Chat Completions), so the
gateway passes the body on as it is, minus its own load fields, and keeps one rule of its own: thinking is off unless
the call asks for it (gateway._thinking_default), said in each format's words --
- Messages: `thinking: {type: "enabled"[, budget_tokens]}` on, `{type: "disabled"}` off. llama-server reads only
  "enabled" (a budget); without enable_thinking=false a thinking template would think anyway.
- Responses: `reasoning: {effort}`; llama-server turns effort into reasoning_effort ("none" = off).
- Both: the gateway's own `thinking: true|false`, as on /v1/chat/completions.
The result is sent as chat_template_kwargs.enable_thinking, which both converters pass through; an explicit
chat_template_kwargs.enable_thinking from the caller wins."""
from typing import Any, Dict, Optional, Tuple

LOAD_FIELDS = ("gpu_id", "keep_alive", "ctx_size", "parallel", "mtp")


def split(body: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(what goes upstream, the gateway's load fields)."""
    fwd = {k: v for k, v in body.items() if k not in LOAD_FIELDS}
    return fwd, {k: body[k] for k in LOAD_FIELDS if k in body}


def messages_thinking(body: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bool]]:
    """(body for llama-server, True/False when the call says, None = the gateway's default)."""
    if "thinking" not in body:
        return body, None
    fwd = {k: v for k, v in body.items() if k != "thinking"}
    t = body["thinking"]
    if t is True:
        fwd["thinking"] = {"type": "enabled"}
        return fwd, True
    if t is False:
        return fwd, False
    if isinstance(t, dict) and t.get("type") == "enabled":
        fwd["thinking"] = t
        return fwd, True
    if isinstance(t, dict) and t.get("type") == "disabled":
        return fwd, False
    raise ValueError('thinking must be {"type": "enabled"|"disabled"} or true/false')


def responses_thinking(body: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bool]]:
    """(body for llama-server, True/False when the call says, None = the gateway's default)."""
    fwd = dict(body)
    own = fwd.pop("thinking", None)
    if own is not None and not isinstance(own, bool):
        raise ValueError("thinking must be true or false")
    r = fwd.get("reasoning")
    if r is None:
        return fwd, own
    if not isinstance(r, dict):
        raise ValueError('reasoning must be an object, e.g. {"effort": "low"}')
    return fwd, r.get("effort") != "none"
