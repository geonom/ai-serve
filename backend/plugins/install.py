"""Installing a plugin by a click -- pure rules; the jobs are in backend/plugins/install_jobs.py, the endpoints in
backend/routers/plugins.py, tests tests/unit/test_plugin_install.py. Owner 2026-12-03 (TODO.md, step B2).

Threat model: installing runs someone else's code (the plugin's setup.sh) with the owner's rights. So:
- only the owner, at home (`refusal`): requests the access policy let in as this machine or the owner's own devices
  -- never on the API key alone, and never for someone an app acts for (a request carrying one of
  DELEGATED_HEADERS, which an installation's own additions may name);
- the body is exactly {"id"} -- an entry of the list of known plugins (sources.py) -- or {"url"} (+ "name"),
  checked like `./ai-serve plugin add` (installer/plugins.py); an installed, unpublished or unsupported entry is
  refused;
- the plan shown before the yes is built from data only: the list entry, the cloned manifest (read, not run) and
  the command that would run. Nothing of the cloned repository runs before the owner says yes;
- a job only moves forward (`advance`); nothing is deleted automatically -- a declined or failed install leaves its
  folder for the owner to delete or set up later."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

from backend.plugins import sources as S
from installer.plugins import PluginError, check_url, name_for, network_problem  # noqa: F401 (rule used by the jobs)

OWNER_AT_HOME = frozenset({"this machine", "owner's tailnet device", "owner via Tailscale Serve"})
DELEGATED_HEADERS: list = []   # headers that say an app acts for someone else; filled by an installation's additions

STEPS = {
    "cloning": {"awaiting_confirmation", "done", "failed", "waiting_for_network"},      # done: nothing to set up
    "awaiting_confirmation": {"setting_up", "declined"},
    "setting_up": {"done", "failed", "cancelled", "waiting_for_network"},
    # owner 2026-12-12, on a train: a step that lost the network waits for it and goes on by itself; any failed step
    # can be tried again (a failed setup again runs the setup the owner said yes to -- the same folder, same command)
    "waiting_for_network": {"cloning", "setting_up", "failed", "cancelled"},
    "failed": {"cloning", "setting_up"},
}
FINAL = frozenset({"done", "failed", "declined", "cancelled"})


class InstallError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def refusal(access_reason: Optional[str], headers: Mapping[str, str]) -> Optional[str]:
    """None = the owner at home; else why not."""
    lower = {k.lower() for k in headers}
    if any(h in lower for h in DELEGATED_HEADERS):
        return "installing plugins is only possible for the owner, at home"
    if access_reason not in OWNER_AT_HOME:
        return "only the owner installs plugins -- from this machine or their own devices, not with an API key"
    return None


@dataclass(frozen=True)
class Target:
    folder: str
    url: str
    source: Optional[S.PluginSource]
    setup_args: Tuple[str, ...]
    resume: bool = False        # the folder is here already (cloned, not confirmed): no clone, its plan again


def waiting_folders(rows: Iterable[Tuple[str, str, bool]], plugins_dir: str) -> Dict[str, str]:
    """Folder name -> manifest id of the plugins cloned into `plugins_dir` but not set up (not confirmed, or their
    setup.sh didn't run through). rows: (manifest id, project dir, set up)."""
    root = os.path.realpath(plugins_dir)
    return {os.path.basename(d): mid for mid, d, ok in rows
            if not ok and os.path.dirname(os.path.realpath(d)) == root}


def resume_target(body: Any, waiting: Mapping[str, str], sources: Sequence[S.PluginSource]) -> Optional[Target]:
    """{"folder": "<name>"}, or {"id"} of a listed plugin whose folder is waiting: set up what is here -- its plan again
    and the owner's yes; nothing is cloned (owner 2026-12-09: confirming later was missing). None: the normal way."""
    if not isinstance(body, dict):
        return None
    if set(body) == {"folder"}:
        folder = body["folder"]
        if not isinstance(folder, str) or folder not in waiting:
            raise InstallError(404, f"no plugin folder {folder!r} waiting to be set up")
        src = next((s for s in sources if s.manifest_id == waiting[folder]), None)
    elif set(body) == {"id"}:
        src = S.find(sources, body["id"]) if isinstance(body["id"], str) else None
        folder = next((f for f, mid in waiting.items() if src and mid == src.manifest_id), None)
        if folder is None:
            return None
    else:
        return None
    return Target(folder, src.repo if src else "", src, src.setup_args if src else (), resume=True)


def target(body: Any, sources: Sequence[S.PluginSource], installed: Set[str], platform: str) -> Target:
    if not isinstance(body, dict) or not body:
        raise InstallError(400, 'send {"id": "<from GET /api/plugins/available>"} or {"url": "<git URL>"}')
    keys = set(body)
    if keys == {"id"}:
        pid = body["id"]
        src = S.find(sources, pid) if isinstance(pid, str) else None
        if src is None:
            raise InstallError(400, f"no plugin {pid!r} in the list (GET /api/plugins/available)")
    elif keys in ({"url"}, {"url", "name"}):
        try:
            url = check_url(body["url"] if isinstance(body["url"], str) else "")
            name = body.get("name")
            if name is not None and not isinstance(name, str):
                raise PluginError("name must be text")
            folder = name_for(url, name)
        except PluginError as e:
            raise InstallError(400, str(e))
        src = next((s for s in sources if S._same_repo(s.repo, url)), None)
        if src is None:
            return Target(folder, url, None, ())
    else:
        raise InstallError(400, 'send exactly {"id"} or {"url"} (with an optional "name")')
    st = S.state(src, installed, platform)
    if st == "installed":
        raise InstallError(409, f"{src.name} is installed already")
    if st == "unpublished":
        raise InstallError(400, f"{src.name} has no published repository yet")
    if st == "unsupported":
        raise InstallError(400, f"{src.name} doesn't run on {platform} ({', '.join(src.platforms)} only)")
    return Target(src.id, src.repo, src, src.setup_args)


# Owner 2026-12-09: an installed plugin can reach everything the owner's account can (files, tokens, network) -- the
# protection is a look at it before the yes, so the plan recommends one.
REVIEW_HINT = (" Once installed, it can reach everything your account can: look at the repository first, or have an "
               "assistant such as Claude review it.")


def plan(tg: Target, info: Dict[str, Any]) -> Dict[str, Any]:
    """What the owner is asked about -- from data only (installer.plugins.describe() reads the manifest)."""
    src = tg.source
    return {
        "folder": info.get("dir"), "repo": tg.url, "manifest_id": info.get("id"), "name": info.get("name"),
        "port": info.get("port"), "provides": list(info.get("provides") or []),
        "size_gb": src.size_gb if src else None, "license": src.license if src else "",
        "description": src.description if src else "", "official": bool(src and src.official),
        "setup": ({"command": ["bash", "setup.sh", *tg.setup_args], "cwd": info.get("dir")}
                  if info.get("setup") else None),
        "start": list(info.get("command") or []),
        "warning": (f"setup.sh comes from {tg.url} and runs with your rights; it may download several GB. "
                    f"Nothing of it ran yet." if info.get("setup") else
                    f"It has no setup step; its start command ({' '.join(info.get('command') or [])}) comes from "
                    f"{tg.url} and runs with your rights whenever its abilities are needed. Nothing of it ran yet.")
                   + REVIEW_HINT,
    }


def advance(current: str, to: str) -> str:
    if to not in STEPS.get(current, ()):
        raise InstallError(409, f"the install is {current}; it can't become {to}")
    return to


# a shaky connection (owner 2026-12-12, on a train: uv gave up after 3 retries in ~45 s): longer waits, more tries;
# the owner's own values win. Older uv versions ignore names they don't know.
SETUP_NET_DEFAULTS = {"UV_HTTP_TIMEOUT": "180", "UV_HTTP_CONNECT_TIMEOUT": "30", "UV_HTTP_RETRIES": "10"}


def setup_environment(base: Mapping[str, str], uv_dir: Optional[str] = None, attempt: int = 1) -> Dict[str, str]:
    """A plugin's setup.sh gets what any app gets (services' child_environment: none of the gateway's secrets, not
    its Python), plus uv first on PATH -- the plugins' setup scripts call `uv` -- and patient download settings.
    From the second attempt on, git inside the setup fetches over HTTP/1.1 (git's "Error in the HTTP2 framing layer"
    on a shaky line)."""
    from backend.services.domain import child_environment
    env = child_environment(base, {})
    if uv_dir:
        env["PATH"] = uv_dir + os.pathsep + env.get("PATH", "")
    for k, v in SETUP_NET_DEFAULTS.items():
        env[k] = base.get(k) or v
    if attempt > 1:
        n = int(env.get("GIT_CONFIG_COUNT", "0") or 0)
        env.update({"GIT_CONFIG_COUNT": str(n + 1), f"GIT_CONFIG_KEY_{n}": "http.version",
                    f"GIT_CONFIG_VALUE_{n}": "HTTP/1.1"})
    return env
