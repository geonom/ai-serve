"""Notices for the person at this machine (backend/notices.py, rules backend/notice_rules.py): the menu bar icon and
the dashboard read GET /api/notices; the owner sets what may pop up at /api/notices/settings."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request

from backend import notice_rules as N
from backend import notices

router = APIRouter()


@router.get("/api/notices", summary="What waits for the person, and what may pop up as a system notification")
async def list_notices(request: Request):
    return await notices.current(notices.person_of(request))


@router.get("/api/notices/settings", summary="Notices at all, which kinds, which sources")
async def get_settings():
    return {**notices.load_settings().public(), "kinds_known": list(N.KINDS), "sources": notices.sources()}


@router.put("/api/notices/settings", summary="{\"enabled\", \"kinds\", \"muted\"} (owner at home)")
async def put_settings(request: Request, body: Any = Body(...)):
    from backend.plugins.install import refusal
    why = refusal(getattr(request.state, "access", None), request.headers)
    if why:
        raise HTTPException(status_code=403, detail=why.replace("installs plugins", "changes notices")
                            .replace("installing plugins", "changing notices"))
    try:
        settings = N.parse_settings(body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    notices.save_settings(settings)
    return {**settings.public(), "kinds_known": list(N.KINDS), "sources": notices.sources()}
