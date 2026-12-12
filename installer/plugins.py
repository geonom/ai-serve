"""Adding plugins by git URL (`./ai-serve plugin add <url>`) -- the owner: other repos must be as easy to use as the
bundled plugins, "angegeben als git url, um sie einfach selber zu installieren".

Threat model: a plugin is someone else's code that ai-serve will start. Adding one is always the owner's explicit
act at the terminal; these rules make sure the URL can only mean "clone this repository" -- https:// or ssh (git@host:
path) only, never a local path or file://, nothing that git would read as an option, no whitespace or control
characters -- that the folder name is plain, that nothing existing is overwritten, that the plugin's manifest is
checked like any app's (backend/services/domain.py) before it counts, and that its setup.sh runs only after the owner
said yes (it is code from the internet). Tests: tests/unit/test_installer_plugins.py."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional

# host and user start with a letter or digit: one starting with "-" could read as an option to ssh/git
# (`git@-oProxyCommand…`; security review 2026-12-09 -- modern git refuses those itself, this doesn't rely on it)
_HOST = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_HTTPS = re.compile(r"^https://" + _HOST + r"(:\d{1,5})?(/[A-Za-z0-9._~%+-]+)+/?$")
_SSH = re.compile(r"^(ssh://)?[A-Za-z0-9][A-Za-z0-9._-]*@" + _HOST + r"[:/][A-Za-z0-9._~/+-]+$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class PluginError(ValueError):
    def __init__(self, message: str = "", network: bool = False):
        super().__init__(message)
        self.network = network          # the connection failed, not the plugin: worth trying again later


# what a lost or shaky connection looks like in git's, curl's, uv's and Python's words (owner 2026-12-12, on a train:
# pypi timeouts in uv, "Error in the HTTP2 framing layer" from git); matched case-insensitively
NETWORK_SIGNS = (
    "timed out", "timeout", "could not resolve host", "name resolution", "name or service not known",
    "nodename nor servname", "network is unreachable", "no route to host", "connection reset", "connection refused",
    "connection closed", "connection aborted", "failed to connect", "client error (connect)", "failed to fetch",
    "error sending request", "unable to access", "http2 framing layer", "rpc failed", "early eof",
    "unexpected disconnect", "remote end hung up", "ssl_error_syscall", "tls handshake", "broken pipe",
    "temporarily unavailable", "network unreachable",
)


def network_problem(text: str) -> bool:
    t = (text or "").lower()
    return any(sign in t for sign in NETWORK_SIGNS)


def check_url(url: str) -> str:
    url = url or ""          # no stripping: a URL with whitespace or a newline is refused, not repaired
    if not url or url.startswith("-") or any(ord(c) < 33 for c in url):
        raise PluginError("give a git URL (https://… or git@host:owner/repo)")
    if url.startswith(("file:", "/", ".", "~")) or "::" in url or "/../" in url + "/" or "/./" in url + "/":
        raise PluginError("only remote repositories (https:// or ssh), never local paths")
    if not (_HTTPS.match(url) or _SSH.match(url)):
        raise PluginError("only https://host/owner/repo or git@host:owner/repo")
    return url


def name_for(url: str, name: Optional[str] = None) -> str:
    n = (name or re.split(r"[/:]", url.rstrip("/"))[-1]).lower()
    n = n[:-4] if n.endswith(".git") else n
    if not _NAME.match(n) or n in (".", ".."):
        raise PluginError(f"plugin folder name {n!r}: lowercase letters, digits, . _ - (pass --name)")
    return n


CLONE_ATTEMPTS = 4
CLONE_WAITS_S = (5, 15, 45)            # between attempts, growing: a tunnel, a dead spot


def clone_with_retries(url: str, dest: Path, run: Callable = subprocess.run, sleep: Callable = None) -> None:
    """`git clone` that survives a shaky connection (owner 2026-12-12: on a train it failed once with exit 128 and
    the dashboard showed only that). A network failure is tried again after a growing pause; after an HTTP/2 error
    git is asked for HTTP/1.1. Any other failure stops at once. A half-made folder this call created is removed
    before the next attempt; a folder that was there before is never touched. The error carries git's own words."""
    import time
    sleep = sleep or time.sleep
    dest = Path(dest)
    existed = dest.exists()
    http1, last = False, ""
    for attempt in range(1, CLONE_ATTEMPTS + 1):
        # `--` ends options: the URL can't be read as one; no submodules, shallow
        cmd = ["git"] + (["-c", "http.version=HTTP/1.1"] if http1 else []) + \
            ["clone", "--depth", "1", "--", url, str(dest)]
        r = run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return
        last = "\n".join(line for line in (r.stderr or "").strip().splitlines()[-3:]) or f"git ended with {r.returncode}"
        if not existed and dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        if not network_problem(last):
            raise PluginError(f"git clone failed: {last}")
        http1 = http1 or "http2" in last.lower()
        if attempt < CLONE_ATTEMPTS:
            sleep(CLONE_WAITS_S[min(attempt - 1, len(CLONE_WAITS_S) - 1)])
    raise PluginError(f"git clone failed after {CLONE_ATTEMPTS} attempts, the connection looks broken: {last}",
                      network=True)


def _git_clone(url: str, dest: Path) -> None:
    clone_with_retries(url, dest)


# a clone whose setup.sh hasn't run through yet carries this file; such a plugin is listed as "not set up", not as
# installed (2026-12-06: after "Not now" the Plugins card called it installed). Folders without it count as set up.
NOT_SET_UP = ".ai-serve-not-set-up"


def mark_not_set_up(folder: Path) -> None:
    (Path(folder) / NOT_SET_UP).write_text("not confirmed, or its setup.sh hasn't run through -- ai-serve doesn't "
                                           "start it. Set it up in the dashboard (Apps & Services, Plugins: "
                                           "Set up ...), or delete this folder\n")


def mark_set_up(folder: Path) -> None:
    (Path(folder) / NOT_SET_UP).unlink(missing_ok=True)


def is_set_up(folder: Path) -> bool:
    return not (Path(folder) / NOT_SET_UP).exists()


def add(url: str, plugins_dir: Path, name: Optional[str] = None,
        clone: Callable[[str, Path], None] = _git_clone) -> Dict:
    """Clone a plugin into plugins/<name> and check its manifest. Returns what it is (for the owner to confirm the
    setup step). A clone without a valid manifest is removed again (only what this call just created)."""
    url = check_url(url)
    n = name_for(url, name)
    dest = plugins_dir / n
    if dest.exists():
        raise PluginError(f"{dest} exists already")
    plugins_dir.mkdir(parents=True, exist_ok=True)
    clone(url, dest)
    try:
        info = describe(dest)
    except PluginError:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    # until the owner's yes, also without setup.sh: its start command is code from the internet too (security review
    # 2026-12-09) -- a folder marked so is never started (registry.ensure_running, services' start, autostart)
    mark_not_set_up(dest)
    return info


# --- moving a bundled plugin folder onto its own repository (step A4, owner 2026-12-03) ---------------------------
# Until 2026-12-03 the plugins came bundled under plugins/<x>-serve; now each has a repository of its own. A pull of
# ai-serve removes their code from plugins/ but leaves what was never tracked (venvs, models, ComfyUI, data). `adopt`
# turns such a folder, in place, into a clone of the plugin's repository: the code comes back, the rest stays.

def _adopt_into(url: str, dest: Path) -> Dict:
    """git init + fetch + checkout in an existing folder: tracked files come from the repository (an old copy of one
    is replaced), untracked ones are kept. Then its manifest is checked."""
    def run(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=dest, check=True, capture_output=True, text=True).stdout
    run("init", "-q")
    run("remote", "add", "origin", "--", url)
    # the repository's default branch, tracked like `git clone` does -- else `git pull` has nothing to pull from
    # (2026-12-03, Mac: adopted folders couldn't be updated)
    ref = next((line.split()[1] for line in run("ls-remote", "--symref", "origin", "HEAD").splitlines()
                if line.startswith("ref:")), "refs/heads/main")
    branch = ref.removeprefix("refs/heads/")
    run("fetch", "-q", "--depth", "1", "origin", f"+{ref}:refs/remotes/origin/{branch}")
    run("checkout", "-q", "-f", "-B", branch, f"origin/{branch}")
    run("branch", "-q", f"--set-upstream-to=origin/{branch}", branch)
    return describe(dest)


def adopt(url: str, folder: Path, plugins_dir: Path, into: Callable[[str, Path], Dict] = _adopt_into) -> Dict:
    url = check_url(url)
    folder, plugins_dir = Path(folder), Path(plugins_dir)
    try:
        inside = folder.resolve().parent == plugins_dir.resolve()
    except OSError:
        inside = False
    if not inside or not folder.is_dir():
        raise PluginError(f"{folder} is not a folder in {plugins_dir}")
    if (folder / ".git").exists():
        raise PluginError(f"{folder} is a git checkout already -- update it with git pull")
    return into(url, folder)


def legacy_folders(plugins_dir: Path, sources) -> List[Dict]:
    """Folders of plugins that came bundled and now have a repository of their own (sources' legacy_folder):
    state code_missing (a pull removed the code -- adopt it) or bundled (still the old copy -- adopting is optional).
    Folders that are git checkouts already aren't listed."""
    out = []
    for s in sources:
        name = getattr(s, "legacy_folder", "")
        d = Path(plugins_dir) / name if name else None
        if d is None or not d.is_dir() or (d / ".git").exists():
            continue
        state = "bundled" if (d / "llama-serve.service.json").is_file() else "code_missing"
        out.append({"folder": name, "dir": str(d), "source": s.id, "repo": s.repo, "state": state})
    return out


def describe(d: Path) -> Dict:
    from backend.services.domain import ManifestError, ServiceManifest   # the same checks as Apps & Services
    import json
    f = d / "llama-serve.service.json"
    if not f.is_file():
        raise PluginError(f"{d.name}: no llama-serve.service.json -- not an ai-serve app or plugin")
    try:
        m = ServiceManifest.from_dict(json.loads(f.read_text(encoding="utf-8")), d)
    except (ManifestError, ValueError) as e:
        raise PluginError(f"{d.name}: manifest not valid: {e}")
    return {"id": m.id, "name": m.name, "dir": str(d), "port": m.port, "command": list(m.command),
            "provides": sorted(m.provides), "setup": (d / "setup.sh").is_file()}


def listing(*dirs: Path) -> List[Dict]:
    out = []
    for root in dirs:
        for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
            try:
                out.append(describe(d))
            except PluginError as e:
                out.append({"dir": str(d), "error": str(e)})
    return out
