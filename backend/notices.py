"""Notices for the person at this machine: gathers what may deserve one (tool calls and plugin setups waiting for a
yes, and what running plugins say at their `notices` endpoint) and keeps the board (rules in backend/notice_rules.py).
The owner's settings live in NOTICE_SETTINGS_FILE (default notice_settings.json). Tests:
tests/unit/test_notices_api.py.

Plugins are asked, they never post: the gateway calls the `notices` endpoint a plugin's manifest declares, on the
plugin's own port, so it knows who said it. Plugins that don't run aren't started for it."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend import notice_rules as N
from backend.plugins.coalesce import coalesced

logger = logging.getLogger("ai-serve-ui.notices")
SETTINGS_FILE = Path(os.environ.get("NOTICE_SETTINGS_FILE", "notice_settings.json"))
BOARD = N.Board()
BOARD_STARTED = time.time()     # ids start again at 1 with a new board: clients forget what they showed when it changes
PLUGIN_TIMEOUT_S = 2.0
_last_plugin_errors: Dict[str, List[str]] = {}


def load_settings() -> N.Settings:
    try:
        return N.parse_settings(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return N.Settings()
    except (OSError, ValueError) as e:
        logger.warning(f"notice settings unreadable ({e}): defaults")
        return N.Settings()


def save_settings(settings: N.Settings) -> None:
    tmp = SETTINGS_FILE.with_name(SETTINGS_FILE.name + ".tmp")
    tmp.write_text(json.dumps(settings.public(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, SETTINGS_FILE)


def notice_plugins() -> List[Any]:
    """Plugins whose manifest declares a `notices` endpoint (in any capability), one per plugin."""
    from backend.plugins import registry
    out: Dict[str, Any] = {}
    for m in registry._manifests():
        for cap, prov in (getattr(m, "provides", None) or {}).items():
            if "notices" in prov.endpoints and m.id not in out:
                out[m.id] = registry.Plugin(m.id, m.name, m.port, prov, m)
    return [out[k] for k in sorted(out)]


async def _from_plugin(p: Any) -> List[N.Candidate]:
    from backend.plugins import registry
    if (await registry.owner(p))[0] == "foreign":      # another program on its port is not this plugin
        return []
    try:
        r = await registry.call(p, "notices", timeout=PLUGIN_TIMEOUT_S)
        raw = r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return []                                    # not running (or not answering): nothing to say
    got, errors = N.from_plugin(p.id, raw)
    if errors and errors != _last_plugin_errors.get(p.id):
        logger.warning(f"notices of {p.id}: {'; '.join(errors[:3])}")
    _last_plugin_errors[p.id] = errors
    return got


def _waiting_here(person: str) -> List[N.Candidate]:
    from backend.plugins import install_jobs
    from backend.plugins import tools as hub
    confs = [c.public() for c in hub.CONFIRMATIONS.pending(person, time.time())]
    names = {p.id: p.name for p in _all_plugins()}
    return N.from_confirmations(confs, names) + N.from_install_jobs(install_jobs.JOBS.values())


def _all_plugins() -> List[Any]:
    from backend.plugins import registry
    return [m for m in registry._manifests() if getattr(m, "provides", None)]


@coalesced
async def current(person: str) -> Dict[str, Any]:
    """The board now: {"notices": [...], "settings": {...}, "started"}. Each notice: id (new = not shown before),
    source, source_name, kind, key, text, count, since, notify (may pop up as a system notification), allowed (the
    settings let it). `started`: when this board began (a gateway restart starts a new one; ids begin at 1 again)."""
    candidates = _waiting_here(person)
    for got in await asyncio.gather(*(_from_plugin(p) for p in notice_plugins())):
        candidates += got
    settings = load_settings()
    BOARD.update(candidates, time.time(), settings)
    names = {"ai-serve": "ai-serve", **{m.id: m.name for m in _all_plugins()}}
    rows = [{**n, "source_name": names.get(n["source"], n["source"])} for n in BOARD.notices()]
    return {"notices": rows, "settings": settings.public(), "started": BOARD_STARTED}


def sources() -> List[Dict[str, str]]:
    """Who may give notices, for the settings: ai-serve itself, plugins with tools (their calls may wait for a yes)
    and plugins with a `notices` endpoint."""
    out = {"ai-serve": "ai-serve"}
    try:
        from backend.plugins import registry
        for p in registry.providers("tools"):
            out.setdefault(p.id, p.name)
        for p in notice_plugins():
            out.setdefault(p.id, p.name)
    except Exception as e:   # the settings page must open even when a manifest is broken
        logger.debug(f"notice sources: {e}")
    return [{"id": k, "name": v} for k, v in out.items()]


def person_of(request: Optional[Any]) -> str:
    from backend.routers.media import _person
    return _person(request)
