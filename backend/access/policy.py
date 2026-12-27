"""Who may use the dashboard and the local APIs. Pure -- no I/O; the adapter is
backend/access/middleware.py (which looks up `tailscale whois` and the owner).

Why (architecture review 2026-10-16): the backend listens on 0.0.0.0:8030 and had no
key, so every device on the LAN or tailnet could load/stop models, start/stop
services and pause/cancel/delete training jobs.

Vocabulary:
- Peer: the address the request came from. uvicorn rewrites it from
  X-Forwarded-For only for loopback peers (forwarded_allow_ips="127.0.0.1", set
  explicitly in main.py), so a rewritten peer was loopback -- the most trusted class
  -- and the rewrite can only make it look *less* trusted, never more.
- Network: the private overlay network comes from backend/network (Tailscale by
  default; static/WireGuard/Nebula/... or none). "tailnet" below means that network.
- Owner: the Tailscale login owning this machine. Its devices are trusted like this
  machine; other users' shared-in devices are not.
- Open paths: prefixes whose endpoints check a credential of their own (OpenPath). None by
  default; an installation's own additions may name some, and whether a request from the
  internet may reach them.
- ApiKey: LLAMA_SERVE_API_KEY, an alternative credential for clients that are neither
  this machine nor the owner's tailnet devices (e.g. the LAN), as `Authorization: Bearer`
  or `x-api-key` (Anthropic's clients). Shorter than 32 chars = disabled. Never an extra
  requirement for loopback or the owner's devices.
- Requests from the internet: tunnels mark what they forward (Tailscale Funnel sets
  `Tailscale-Funnel-Request` and strips a client's own copy, Cloudflare Tunnel sets
  `Cf-Connecting-Ip`). Such a request gets nothing but an open path meant for it,
  whatever else it carries -- even if a tunnel is set up to forward more.
- Host and Origin (2026-10-23, DNS rebinding and cross-site requests): requests trusted
  for where they come from (this machine, the owner's tailnet devices) must name this
  machine in Host -- an IP address, localhost or one of its names -- and, if they carry
  an Origin, come from a page of this machine (its names or its own addresses). A page
  that re-points its name at 127.0.0.1 sends Host = its own name; a page anywhere else
  sends a foreign Origin. Credential holders (an open path's own credential, the API key) are
  not affected -- a page can't forge those. Switched on by `known_hosts` (main.py)."""
import enum
import hmac
import ipaddress
import posixpath
import re
from dataclasses import dataclass
from typing import Callable, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

INTERNET_MARKERS = ("tailscale-funnel-request", "cf-connecting-ip")


def from_internet(headers: Mapping[str, str], markers: Iterable[str] = INTERNET_MARKERS) -> bool:
    """Did a tunnel forward this request from the internet?"""
    wanted = {m.lower() for m in markers}
    return any(k.lower() in wanted for k in headers)


@dataclass(frozen=True)
class OpenPath:
    """A path prefix (ending in "/") whose endpoints check a credential of their own; `from_internet`: may a
    request from the internet reach it."""
    prefix: str
    from_internet: bool = False

    def covers(self, path: str) -> bool:
        if "\\" in path or "%" in path or any(s in (".", "..") for s in path.split("/")):
            return False
        normalized = posixpath.normpath(path)
        return path.startswith(self.prefix) and (normalized + "/").startswith(self.prefix) \
            and normalized != self.prefix.rstrip("/")


class PeerKind(enum.Enum):
    LOOPBACK = "loopback"
    TAILNET = "tailnet"
    OTHER = "other"


def _tailscale_ranges(peer: str) -> bool:
    from backend.network import TailscaleProvider, in_networks
    return in_networks(TailscaleProvider.networks, peer)


def classify_peer(peer: Optional[str], is_private: Callable[[str], bool] = None) -> PeerKind:
    """TAILNET = the private overlay network of the configured provider
    (backend/network) -- Tailscale's ranges unless told otherwise."""
    try:
        ip = ipaddress.ip_address(peer or "")
    except ValueError:
        return PeerKind.OTHER
    if ip.is_loopback:
        return PeerKind.LOOPBACK
    if (is_private or _tailscale_ranges)(str(ip)):
        return PeerKind.TAILNET
    return PeerKind.OTHER


class ApiKey:
    MIN_LENGTH = 32
    __slots__ = ("_secret",)

    def __init__(self, raw: Optional[str]):
        raw = (raw or "").strip()
        self._secret = raw.encode() if len(raw) >= self.MIN_LENGTH else None

    @property
    def enabled(self) -> bool:
        return self._secret is not None

    def matches(self, authorization: Optional[str]) -> bool:
        if self._secret is None or not (authorization or "").startswith("Bearer "):
            return False
        return hmac.compare_digest(authorization[7:].encode(), self._secret)

    def matches_any(self, headers: Mapping[str, str]) -> bool:
        """`Authorization: Bearer <key>` or `x-api-key: <key>` (Anthropic's clients, /v1/messages): the exact key in
        either. `headers` with lower-case names."""
        if self._secret is None:
            return False
        if self.matches(headers.get("authorization")):
            return True
        x = headers.get("x-api-key")
        return x is not None and hmac.compare_digest(x.encode(), self._secret)

    def __repr__(self) -> str:
        return f"ApiKey({'***' if self.enabled else 'disabled'})"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


KnownHosts = Tuple[FrozenSet[str], FrozenSet[str]]   # (this machine's names, its own IP addresses)


def _ip(value: str) -> Optional[ipaddress._BaseAddress]:
    try:
        return ipaddress.ip_address(value.strip("[]"))
    except ValueError:
        return None


def _host_name(host: str) -> str:
    """'my-pc:8030' -> 'my-pc', '[::1]:8030' -> '::1'."""
    host = host.strip()
    if host.startswith("["):
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def host_problem(headers: Mapping[str, str], known: KnownHosts) -> Optional[str]:
    """Why Host/Origin don't name this machine -- None if they do (or are absent)."""
    names, own_ips = {n.lower() for n in known[0]}, known[1]
    host = headers.get("host")
    if host:
        name = _host_name(host).lower()
        if _ip(name) is None and name not in names:
            return (f"unknown host name {name!r} (a page pointing its own name at this machine?) -- "
                    "add it to AI_SERVE_ALLOWED_HOSTS if it is yours")
    origin = headers.get("origin")
    if origin is not None:
        oh = (urlsplit(origin).hostname or "").lower() if origin != "null" else ""
        ip = _ip(oh) if oh else None
        if not (oh in names or (ip is not None and (ip.is_loopback or str(ip) in own_ips))):
            return f"request from a foreign page (Origin {origin!r})"
    return None


# Owner actions: what installs or runs code, starts/stops things, changes reachability, downloads, manages devices
# (security review 2026-12-09). With an Origin they are taken only from the gateway's own pages (the dashboard).
# llamacpp/: adding, installing, choosing and probing llama.cpp versions (GET /api/llamacpp, a read, stays open).
OWNER_ACTIONS = re.compile(r"^/(terminate$|api/(plugins/add(/|$)|plugins/[^/]+/(install|start|release|settings)$|services/"
                           r"|model-servers|cluster/|models/(hf/|unload)|start$|stop$|gpu/consumers/[^/]+/|door/"
                           r"|llamacpp/|notices/settings$))")
_DEFAULT_PORT = {"http": 80, "https": 443}

# What accounts the owner trusts (AI_SERVE_LOCAL_ACCOUNTS) may not do (owner 2026-12-22: "starten können aber nicht
# installieren"): install or download (plugins, models, llama.cpp versions, devices' runtimes and models) and change
# who may reach what (door shares, service exposure, the tools switched on for agents). Reads stay open.
NOT_FOR_TRUSTED_ACCOUNTS = re.compile(r"^/api/(plugins/add(/|$)|plugins/[^/]+/install$|models/hf/download$|llamacpp(/|$)"
                                      r"|cluster/(enroll|nodes/[^/]+/(runtime|models)$|models$)|door/"
                                      r"|services/[^/]+/exposure$|tools/policy$)")
_READS = frozenset({"GET", "HEAD", "OPTIONS"})


def _same_origin(origin: str, host: str) -> bool:
    """The Origin names the gateway itself: same host and port as the request's Host (default ports filled in)."""
    o = urlsplit(origin)
    scheme = (o.scheme or "").lower()
    if scheme not in _DEFAULT_PORT or not o.hostname:
        return False
    h = urlsplit(f"{scheme}://{host}")
    try:
        o_port, h_port = o.port or _DEFAULT_PORT[scheme], h.port or _DEFAULT_PORT[scheme]
    except ValueError:
        return False
    return (o.hostname.lower(), o_port) == ((h.hostname or "").lower(), h_port)


def page_problem(headers: Mapping[str, str], path: str) -> Optional[str]:
    """Why a credential-less request looks like another page acting as the owner -- None if it doesn't. Browsers mark a
    request a foreign site starts (an <img>, a form, a fetch) `Sec-Fetch-Site: cross-site`, also where they send no
    Origin; owner actions with an Origin must come from the gateway's own page."""
    if (headers.get("sec-fetch-site") or "").lower() == "cross-site":
        return "request started by a foreign site (Sec-Fetch-Site: cross-site)"
    origin = headers.get("origin")
    if origin is not None and OWNER_ACTIONS.match(path) and not _same_origin(origin, headers.get("host") or ""):
        return f"owner actions are taken only from the dashboard itself, not from another page (Origin {origin!r})"
    return None


def _same_login(a: Optional[str], b: Optional[str]) -> bool:
    return bool(a and b and a.strip().lower() == b.strip().lower())


class AccessPolicy:
    def __init__(self, api_key: ApiKey, is_private: Optional[Callable[[str], bool]] = None,
                 known_hosts: Optional[Callable[[], KnownHosts]] = None, open_paths: Sequence[OpenPath] = (),
                 local_accounts: Iterable[str] = ()):
        self.api_key = api_key
        # other accounts on this machine the owner trusts: like the owner, but no installing (NOT_FOR_TRUSTED_ACCOUNTS)
        self.local_accounts = frozenset(a for a in local_accounts if a)
        self.open_paths = list(open_paths)   # an installation's own additions may extend it at start-up
        self.is_private = is_private  # the network provider's overlay ranges
        self.known_hosts = known_hosts  # this machine's names and addresses; None = no Host/Origin check

    def is_loopback(self, peer: Optional[str]) -> bool:
        return classify_peer(peer, self.is_private) is PeerKind.LOOPBACK

    def needs_whois(self, peer: Optional[str]) -> bool:
        return classify_peer(peer, self.is_private) is PeerKind.TAILNET

    def decide(self, peer: Optional[str], path: str, headers: Mapping[str, str],
               owner: Optional[str], peer_login: Optional[str], local_user: Optional[str] = None,
               local_account: Optional[str] = None, method: str = "GET") -> Decision:
        """local_user: whose account opened a loopback connection -- "self" (the gateway's own), "root", "other", or
        None (couldn't be found out: as before). Another account is not "this machine" (security review 2026-12-09:
        on a shared computer it could install plugins as the owner); it needs the API key like another network --
        unless the owner named that account (local_account, the name the lookup found; local_accounts)."""
        h = {k.lower(): v for k, v in headers.items()}
        internet = from_internet(h)
        for op in self.open_paths:
            if op.covers(path) and (op.from_internet or not internet):
                return Decision(True, "open path (own credential)")
        if internet:
            return Decision(False, "requests from the internet are refused")
        if self.api_key.matches_any(h):
            return Decision(True, "API key")
        kind = classify_peer(peer, self.is_private)
        if self.known_hosts is not None and kind is not PeerKind.OTHER:
            problem = host_problem(h, self.known_hosts()) or page_problem(h, path)
            if problem:
                return Decision(False, problem)
        if kind is PeerKind.LOOPBACK:
            if local_user == "other" and local_account and local_account in self.local_accounts:
                if h.get("tailscale-user-login") is not None:
                    return Decision(False, "another account can't pass as Tailscale Serve")
                if method.upper() not in _READS and NOT_FOR_TRUSTED_ACCOUNTS.match(path):
                    return Decision(False, f"account {local_account} may use and start, but installing and changing "
                                           "access are for the owner")
                return Decision(True, f"account {local_account} on this machine")
            if local_user == "other":
                return Decision(False, "another user account on this machine -- it needs the API key "
                                       "(LLAMA_SERVE_API_KEY)")
            serve_login = h.get("tailscale-user-login")
            if serve_login is None:
                return Decision(True, "this machine")
            if _same_login(serve_login, owner):
                return Decision(True, "owner via Tailscale Serve")
            return Decision(False, f"Tailscale user {serve_login} is not the owner")
        if kind is PeerKind.TAILNET:
            if not owner:
                return Decision(False, "Tailscale owner unknown -- tailnet access refused")
            if _same_login(peer_login, owner):
                return Decision(True, "owner's tailnet device")
            return Decision(False, f"tailnet device of {peer_login or 'unknown user'} is not the owner's")
        return Decision(False, "only this machine and the owner's Tailscale devices; "
                               "other networks need the API key (LLAMA_SERVE_API_KEY)")
