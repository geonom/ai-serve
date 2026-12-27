"""Hooks for an installation's own additions: a `playground.private` package, when one is there (its `install()`
returns an `Additions`). Without it the Playground is for its owner only (owner.py) and these hooks do nothing.

The server calls them at fixed points; each default keeps today's owner-only behaviour, so an addition can only
add rules, pages and endpoints -- the policy (policy.py) and the install rules still run before any of them.
"""
from __future__ import annotations

import html
import importlib
import importlib.util
from typing import Any, Dict, List, Mapping, Optional, Tuple

from playground import owner


class Refusal(Exception):
    """An addition refuses a call: answered with `status` and the message; the gateway never sees the call."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Limited(Exception):
    """A limit an addition sets was reached (429). `busy`: only another call of the same person is still running --
    worth waiting for."""
    status = 429

    def __init__(self, message: str, busy: bool = False):
        super().__init__(message)
        self.busy = busy


class Additions:
    """The defaults: the owner only, nothing added."""

    def identify(self, headers: Mapping[str, str], peer: Optional[str], *, app_id: str = "", **kw):
        return owner.identify(headers, peer, app_id=app_id, **kw)

    def seen(self, person) -> None:
        """Every identified call (pages, gateway calls, /sw/)."""

    def before_call(self, person, method: str, path: str, body: Optional[bytes]) -> Tuple[Optional[bytes], Any]:
        """A gateway call about to be forwarded (after the policy): (the body to send, a token for after_call).
        May raise Refusal or Limited."""
        return body, None

    def after_call(self, token: Any, method: str, path: str, status: int, seconds: float) -> None:
        """The call before_call let through has ended (status 0: never answered)."""

    def call_headers(self, person, target: str) -> Dict[str, str]:
        """Extra headers for the gateway."""
        return {}

    def handle(self, handler, person, method: str, path: str, query: Dict[str, List[str]]) -> bool:
        """An own /sw/ endpoint: answer through `handler` and return True; False = not ours."""
        return False

    def budget(self, person):
        """For comparisons: None, or an object with check(images) (may raise Limited), begin() -> ticket (may raise
        Limited) and end(ticket, seconds, done)."""
        return None

    def page(self) -> Dict[str, List[str]]:
        """Files below static/ the page loads too: {"styles": [...], "early": [...] (before the page's own scripts),
        "late": [...] (after them)}."""
        return {}


def page_tags(files: Dict[str, List[str]]) -> Dict[str, str]:
    """The HTML for page()'s files, per place."""
    esc = lambda s: html.escape(s, quote=True)
    return {
        "styles": "".join(f'<link rel="stylesheet" href="{esc(f)}">' for f in files.get("styles", [])),
        "early": "".join(f'<script src="{esc(f)}"></script>' for f in files.get("early", [])),
        "late": "".join(f'<script src="{esc(f)}"></script>' for f in files.get("late", [])),
    }


def load(root: str, gateway: Tuple[str, int]) -> Additions:
    """The installation's own additions when there are any, else the defaults. An addition that is there but
    fails to load stops the start (never silently owner-only with half the rules)."""
    if importlib.util.find_spec("playground.private") is None:
        return Additions()
    return importlib.import_module("playground.private").install(root=root, gateway=gateway)
