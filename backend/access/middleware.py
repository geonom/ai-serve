"""ASGI adapter for backend/access/policy.py: reads the peer from the scope, looks up
the machine's Tailscale owner and the peer's login (`tailscale whois`, cached --
a subprocess per request would be far too slow), refuses with 403 (websockets:
close 1008). Logs each refused peer/reason at most once a minute."""
import asyncio
import json
import logging
import time
from typing import Any, Callable, Dict, Optional, Tuple

from backend.access.policy import AccessPolicy

logger = logging.getLogger("ai-serve-ui.access")

_WHOIS_TTL_S = 300.0
_WHOIS_NEGATIVE_TTL_S = 30.0
_OWNER_TTL_S = 300.0
_LOG_EVERY_S = 60.0
_LOCAL_TTL_S = 5.0


class AccessMiddleware:
    def __init__(self, app, policy: AccessPolicy, owner: Callable[[], Optional[str]],
                 whois: Callable[[str], Optional[str]],
                 local_user: Optional[Callable[[int, int], Any]] = None):
        self.app = app
        # whose account opened a loopback connection (backend/access/localuser.py); None: not asked
        self._local_user_fn = local_user
        # its answer: local_user, or (local_user, account name) -- localuser.who
        self._local: Dict[Tuple[int, int], Tuple[float, Any]] = {}
        self.policy = policy
        self._owner_fn = owner
        self._whois_fn = whois
        self._owner: Tuple[float, Optional[str]] = (0.0, None)
        self._whois: Dict[str, Tuple[float, Optional[str]]] = {}
        self._logged: Dict[Tuple[str, str], float] = {}

    async def _owner_login(self) -> Optional[str]:
        expires, value = self._owner
        if time.monotonic() < expires:
            return value
        try:
            value = await asyncio.to_thread(self._owner_fn)
        except Exception:
            value = None
        self._owner = (time.monotonic() + (_OWNER_TTL_S if value else _WHOIS_NEGATIVE_TTL_S), value)
        return value

    async def _peer_login(self, peer: str) -> Optional[str]:
        hit = self._whois.get(peer)
        if hit and time.monotonic() < hit[0]:
            return hit[1]
        try:
            login = await asyncio.to_thread(self._whois_fn, peer)
        except Exception:
            login = None
        self._whois[peer] = (time.monotonic() + (_WHOIS_TTL_S if login else _WHOIS_NEGATIVE_TTL_S), login)
        return login

    async def _local_user(self, scope, peer: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        """Only for loopback peers; one lookup per connection (its two ports) for a few seconds, in a thread (macOS:
        ~13 ms per sysctl read, measured 2026-12-09). A failing lookup is "unknown" -- the policy then behaves as
        before."""
        if self._local_user_fn is None or not peer or not self.policy.is_loopback(peer):
            return None, None
        client, server = scope.get("client"), scope.get("server")
        if not client or not server or not isinstance(client[1], int) or not isinstance(server[1], int):
            return None, None
        key = (client[1], server[1])
        hit = self._local.get(key)
        if hit and time.monotonic() < hit[0]:
            return hit[1]
        try:
            who = await asyncio.to_thread(self._local_user_fn, *key)
        except Exception:
            who = None
        who = tuple(who) if isinstance(who, (tuple, list)) and len(who) == 2 else (who, None)
        if len(self._local) > 4096:
            self._local.clear()
        self._local[key] = (time.monotonic() + _LOCAL_TTL_S, who)
        return who

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        client = scope.get("client")
        peer = client[0] if client else None
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        path = scope.get("path", "")
        login = await self._peer_login(peer) if self.policy.needs_whois(peer) else None
        owner = await self._owner_login()
        local_user, local_account = await self._local_user(scope, peer)
        decision = self.policy.decide(peer=peer, path=path, headers=headers, owner=owner, peer_login=login,
                                      local_user=local_user, local_account=local_account,
                                      method=scope.get("method", "GET"))
        if decision.allowed:
            # why it was let in, for endpoints that allow less than everything allowed here (request.state.access;
            # installing plugins: the owner at home only -- backend/plugins/install.py)
            scope.setdefault("state", {})["access"] = decision.reason
            if local_user == "other" and local_account and decision.reason.startswith("account "):
                # an account the owner named is a person of its own (backend/routers/media.py _person)
                scope["state"]["person"] = f"local:{local_account}"
            return await self.app(scope, receive, send)
        now = time.monotonic()
        if now - self._logged.get((peer or "?", decision.reason), -1e9) > _LOG_EVERY_S:
            self._logged[(peer or "?", decision.reason)] = now
            logger.warning(f"Refused {scope.get('method', 'WS')} {path!r} from {peer}: {decision.reason}")
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": f"Access denied: {decision.reason}"}).encode()
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
