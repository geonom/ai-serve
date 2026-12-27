"""Who is using the Playground: its owner, at this machine or on their own devices -- nobody else.

Threat model: the server listens on 127.0.0.1; ai-serve decides who may reach it (this machine, the owner's own
Tailscale devices through Tailscale Serve). A request is the owner only when
- it came over loopback (anything else: nobody -> 401);
- Host names this machine (an IP address, localhost, or a name in `LLAMA_SERVE_LOCAL_HOSTS` -- ai-serve passes this
  machine's names and addresses) and an Origin, when present, is one of those too. Otherwise any web page could act
  as the owner: one that points its own name at 127.0.0.1 (DNS rebinding) or one posting here (foreign Origin);
- Tailscale Serve brought it (`Tailscale-User-Login`): only if that is `LLAMA_SERVE_OWNER_TAILSCALE_LOGIN`; a
  Tailscale Funnel request (`Tailscale-Funnel-Request`, the internet) is nobody;
- no sign-in proxy in front vouches for someone (a signed `X-...-Identity` / `X-...-Jwt-Assertion` header): such a
  request is someone else, never the owner at this machine.
- another user account on this machine (owner 2026-12-22: own areas for every person): with the request's ports
  (`connection`) the account that opened the connection decides -- the Playground's own account (and root, unknown)
  is the owner; an account named in `AI_SERVE_LOCAL_ACCOUNTS` is the person "local:<name>" (own gallery and
  comparisons, nothing owner-only); any other account is nobody.
The owner's account id (`LLAMA_SERVE_OWNER_SUB`, given by ai-serve; "owner" otherwise) keys their saved data.
Tests: tests/test_owner.py.
"""
from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Set, Tuple
from urllib.parse import urlsplit


from playground.localuser import who as connection_account


class Unauthenticated(Exception):
    """Nobody we know -- answer 401."""


@dataclass(frozen=True)
class Person:
    sub: str
    name: str
    email: Optional[str]
    via: str          # "local" (at this machine) | "tailscale" (the owner via Serve) | "local-account" (another
    #                   account on this machine)
    is_owner: bool


# a proxy in front that signs who is behind it -- that someone is not the owner sitting here
_VOUCHED = re.compile(r"^x-.+-(identity|jwt-assertion)$", re.IGNORECASE)


def owner_sub() -> str:
    return os.environ.get("LLAMA_SERVE_OWNER_SUB") or "owner"


def _get(headers: Mapping[str, str], name: str) -> Optional[str]:
    for k, v in headers.items():
        if k.lower() == name.lower():
            return v
    return None


def _loopback(peer: Optional[str]) -> bool:
    try:
        ip = ipaddress.ip_address((peer or "").strip("[]"))
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value.strip("[]"))
        return True
    except ValueError:
        return False


def _local_names() -> Set[str]:
    names = {"localhost"}
    for n in os.environ.get("LLAMA_SERVE_LOCAL_HOSTS", "").split(","):
        if n.strip():
            names.add(n.strip().lower())
    return names


def this_machine(headers: Mapping[str, str], extra_names: Set[str] = frozenset()) -> None:
    """Raise Unauthenticated unless Host and Origin (when present) name this machine."""
    names = _local_names() | set(extra_names)
    host = _get(headers, "Host")
    if host:
        h = host.strip().lower()
        h = h[1:h.find("]")] if h.startswith("[") and "]" in h else (h.rsplit(":", 1)[0] if h.count(":") == 1 else h)
        if not _is_ip(h) and h not in names:
            raise Unauthenticated(f"unknown host name {h!r} (add it to LLAMA_SERVE_LOCAL_HOSTS if it is this machine)")
    origin = _get(headers, "Origin")
    if origin is not None:
        oh = (urlsplit(origin).hostname or "").lower() if origin != "null" else ""
        ok = bool(oh) and (oh in names or (_is_ip(oh) and ipaddress.ip_address(oh).is_loopback))
        if not ok:
            raise Unauthenticated(f"request from a foreign page (Origin {origin!r})")


def _account(connection: Optional[Tuple[int, int]],
             account_lookup: Optional[Callable[[int, int], Tuple[Optional[str], Optional[str]]]]):
    if connection is None:
        return None, None
    try:
        return (account_lookup or connection_account)(int(connection[0]), int(connection[1]))
    except Exception:  # a failing lookup is "unknown": as before
        return None, None


def identify(headers: Mapping[str, str], peer: Optional[str], *, app_id: str = "",
             connection: Optional[Tuple[int, int]] = None,
             account_lookup: Optional[Callable[[int, int], Tuple[Optional[str], Optional[str]]]] = None,
             **_ignored) -> Person:
    """The owner, another account the owner named, or Unauthenticated. connection: (client port, server port)."""
    if not _loopback(peer):
        raise Unauthenticated("not from this machine")
    if any(_VOUCHED.match(k) for k in headers):
        raise Unauthenticated("someone signed in elsewhere is not the owner here")
    this_machine(headers)
    if _get(headers, "Tailscale-Funnel-Request") is not None:
        raise Unauthenticated("from the internet")
    ts_login = _get(headers, "Tailscale-User-Login")
    if ts_login is not None:
        owner_login = os.environ.get("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN")
        if not owner_login or ts_login != owner_login:
            raise Unauthenticated("tailnet user who is not the owner")
        return Person(sub=owner_sub(), name="", email=None, via="tailscale", is_owner=True)
    kind, account = _account(connection, account_lookup)
    if kind == "other":
        trusted = {a.strip() for a in os.environ.get("AI_SERVE_LOCAL_ACCOUNTS", "").split(",") if a.strip()}
        if account and account in trusted:
            return Person(sub=f"local:{account}", name=account, email=None, via="local-account", is_owner=False)
        raise Unauthenticated("another user account on this machine -- the owner lets it in with "
                              "AI_SERVE_LOCAL_ACCOUNTS")
    return Person(sub=owner_sub(), name="", email=None, via="local", is_owner=True)
