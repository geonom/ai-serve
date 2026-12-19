"""Anthropic /v1/messages (+ /count_tokens) and OpenAI /v1/responses (+ /input_tokens), relayed to llama-server, which
speaks both itself (2026-12-03; until then the gateway answered 405 and LiteLLM translated). Same path as
/v1/chat/completions: the model is resolved and loaded on demand (also on a device), the instance counts as busy,
keep_alive, a non-streamed call stops when its client goes or on POST /v1/chat/cancel with its X-Request-Id, thinking
off unless asked (rules backend/llm_formats.py). The body goes on as it is; answers and streamed events come back as
llama-server sends them, errors with its status and body. Models behind an llm plugin (Strata, Ollama, LM Studio ...)
are refused with 400: their servers may not know these formats."""
import json
import logging
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ValidationError

from backend import chat_jobs
from backend import llm_formats as F
from backend.gpu_ids import GpuRef
from backend.thinking_rules import DROP, MISSING
from backend.routers import gateway as G

logger = logging.getLogger("ai-serve-ui.llm_formats")
router = APIRouter()

STREAM_TIMEOUT_S = 300.0      # between two pieces of a stream


class _Load(BaseModel):
    gpu_id: GpuRef = None
    keep_alive: Optional[int] = None   # None: a longer time already set stays
    ctx_size: Optional[int] = None
    parallel: Optional[int] = None
    mtp: Optional[bool] = None


async def _body(request: Request) -> Dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="the body must be JSON")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="the body must be a JSON object")
    if not isinstance(body.get("model"), str) or not body["model"].strip():
        raise HTTPException(status_code=400, detail="model is required")
    return body


def _upstream_error(status: int, body: bytes, media_type: Optional[str]) -> Response:
    return Response(content=body, status_code=status, media_type=media_type or "application/json")


async def _relay(request: Request, path: str, fmt: str, counting: bool = False):
    body = await _body(request)
    fwd, load_raw = F.split(body)
    adapter = fwd.pop("adapter", None)
    if adapter is not None and not isinstance(adapter, str):
        raise HTTPException(status_code=400, detail="adapter must be a name")
    device = fwd.pop("device", None)
    try:
        load = _Load(**load_raw)
        fwd, thinking = (F.messages_thinking if fmt == "messages" else F.responses_thinking)(fwd)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=json.loads(e.json()))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # before resolving: that would start the plugin (Strata: every GPU) only for this refusal
    model, adapter = G._split_adapter(body["model"], adapter)
    found = None if adapter else await G.llm_plugins.find(model)
    if found is not None:
        raise HTTPException(status_code=400, detail=f"{found[1]['id']} is served by {found[0].name}, which only takes "
                                                    f"/v1/chat/completions -- use that endpoint for this model")
    up = await G._resolve_upstream(model, adapter=adapter, device=device, gpu_id=load.gpu_id, keep_alive=load.keep_alive,
                                   ctx_size=load.ctx_size, parallel=load.parallel,
                                   use_mtp=True if load.mtp is None else load.mtp)
    if up.kind == "plugin":
        raise HTTPException(status_code=400, detail=f"{up.label} is served by a plugin that only takes "
                                                    f"/v1/chat/completions -- use that endpoint for this model")
    # how much to think, in this model's words (backend/thinking_rules.py); Responses' reasoning.effort is turned into
    # reasoning_effort by llama-server, so it is checked as that
    reasoning = fwd.get("reasoning") if fmt == "responses" and isinstance(fwd.get("reasoning"), dict) else None
    top = reasoning.get("effort", MISSING) if reasoning is not None else fwd.get("reasoning_effort", MISSING)
    plan = G._settle_thinking(thinking, fwd.get("chat_template_kwargs"), top, up)
    if plan.kwargs:
        fwd["chat_template_kwargs"] = dict(plan.kwargs)
    if plan.top_effort is DROP:
        if reasoning is not None:
            fwd["reasoning"] = {k: v for k, v in reasoning.items() if k != "effort"}
        else:
            fwd.pop("reasoning_effort", None)
    elif plan.top_effort is not MISSING:
        if reasoning is not None:
            fwd["reasoning"] = {**reasoning, "effort": plan.top_effort}
        else:
            fwd["reasoning_effort"] = plan.top_effort
    request.state.ai_serve_notices = plan.notices      # sent as X-AI-Serve-Notice (backend/notice_header.py)
    keep = load.keep_alive
    G._begin_request(up)

    if fwd.get("stream") is True and not counting:
        client = G._upstream_client(up, STREAM_TIMEOUT_S)
        try:
            resp = await client.send(client.build_request("POST", up.url(path), json=G._for_upstream(fwd, up),
                                                          headers=up.headers), stream=True)
        except httpx.HTTPError as e:
            await client.aclose()
            G._end_request(up, keep)
            raise HTTPException(status_code=502, detail=f"Upstream unreachable: {type(e).__name__}")
        if resp.status_code >= 400:     # its status and body, not a 200 stream with an error inside
            err = await resp.aread()
            await resp.aclose()
            await client.aclose()
            G._end_request(up, keep)
            return _upstream_error(resp.status_code, err, resp.headers.get("content-type"))

        async def events():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()
                await client.aclose()
                G._end_request(up, keep)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})

    async def call():
        async with G._upstream_client(up, G.CHAT_UPSTREAM_TIMEOUT_S) as client:
            try:
                r = await client.post(up.url(path), json=G._for_upstream(fwd, up), headers=up.headers)
            except httpx.HTTPError as e:
                raise G._timeout_error(e) or HTTPException(status_code=502,
                                                           detail=f"Upstream unreachable: {type(e).__name__}")
        return Response(content=r.content, status_code=r.status_code,
                        media_type=r.headers.get("content-type") or "application/json")

    try:
        if counting:
            return await call()
        return await chat_jobs.run(call(), request.headers.get("x-request-id"), request.is_disconnected)
    finally:
        G._end_request(up, keep)


@router.post("/v1/messages", summary="Anthropic Messages API (relayed to llama-server)")
async def messages(request: Request):
    """Anthropic's Messages format, streamed or not. Extensions as on /v1/chat/completions: gpu_id, keep_alive,
    ctx_size, parallel, mtp; thinking off unless `thinking: {"type": "enabled"}` (or `thinking: true`). The key may
    come as `x-api-key`."""
    return await _relay(request, "/v1/messages", "messages")


@router.post("/v1/messages/count_tokens", summary="Anthropic token counting (relayed to llama-server)")
async def messages_count_tokens(request: Request):
    return await _relay(request, "/v1/messages/count_tokens", "messages", counting=True)


@router.post("/v1/responses", summary="OpenAI Responses API (relayed to llama-server)")
async def responses(request: Request):
    """OpenAI's Responses format, streamed or not; stateless (no previous_response_id, nothing stored). Extensions
    as on /v1/chat/completions; thinking off unless `reasoning: {"effort": ...}` (or `thinking: true`)."""
    return await _relay(request, "/v1/responses", "responses")


@router.post("/v1/responses/input_tokens", summary="OpenAI Responses token counting (relayed to llama-server)")
async def responses_input_tokens(request: Request):
    return await _relay(request, "/v1/responses/input_tokens", "responses", counting=True)
