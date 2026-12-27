"""Several llama.cpp versions side by side -- the rules, pure (the filesystem checks of `find_server` aside); I/O in
backend/llamacpp_service.py, endpoints backend/routers/llamacpp.py, tests tests/unit/test_llamacpp_runtimes.py.

Owner 2026-12-10: Qwen4 needs llama.cpp >= b13004 ("unknown pre-tokenizer type: 'qwen4'" on b12818), while the other
models were verified on b12818. So several versions stay installed, one is the default (LLAMA_SERVER_BIN unless the
owner picks another in the dashboard), the owner may choose one per model, and a load that fails because *this
version cannot run this model* tries another once -- a version known to run it, else the newest installed -- and the
outcome is remembered (`Book`). Out of memory, missing files, ports and GPUs are never the version's fault.

Threat model: a registered version is a program the gateway runs with the owner's rights. So only the owner adds
one (the router: owner at home, like installing a plugin), and `find_server` accepts only a regular, executable file
named llama-server in a fixed place inside the named folder, whose real path (symlinks resolved) stays inside that
folder, that nobody else may write (nor its folder). Prebuilt releases come only from github.com/ggml-org/llama.cpp
release assets with GitHub's sha256 (backend/cluster/runtimes.py + installer/download.py). Nothing is ever deleted:
removing a version from the list leaves its files."""
from __future__ import annotations

import os
import re
import stat
import statistics
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

SERVER = "llama-server"
# where an own build or a plain folder keeps it; a release archive is searched a few levels deep (its layout varies)
LAYOUTS = ("build/bin/llama-server", "bin/llama-server", "llama-server")
RELEASE_DEPTH = 4
SOURCES = ("setting", "release", "build")


class RuntimeRefused(ValueError):
    pass


@dataclass(frozen=True)
class Runtime:
    id: str
    path: str                     # real path of its llama-server
    folder: str                   # the folder it was found in (real path)
    source: str                   # setting (LLAMA_SERVER_BIN) | release (runtimes/, installed by click) | build
    build: Optional[int] = None
    commit: Optional[str] = None
    backend: str = "unknown"      # cuda | rocm | vulkan | metal | sycl | cpu | unknown
    available: bool = True        # the setting's binary may be missing; listed anyway (loads fail as before)

    @property
    def label(self) -> str:
        return f"b{self.build}" if self.build else self.id


# ------------------------------------------------------------------ finding and naming a version

def _inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:
        return False


def _others_write(path: str) -> bool:
    try:
        return bool(os.stat(path).st_mode & stat.S_IWOTH)
    except OSError:
        return False


def _check(candidate: str, folder: str) -> str:
    """The real path of a usable llama-server at `candidate`, or why not."""
    real = os.path.realpath(candidate)
    if not _inside(real, folder):
        raise RuntimeRefused(f"{candidate} points outside {folder}")
    if os.path.basename(real) not in (SERVER, SERVER + ".exe"):
        raise RuntimeRefused(f"{candidate} is a link to {os.path.basename(real)}, not to a llama-server")
    try:
        st = os.stat(real)
    except OSError as e:
        raise RuntimeRefused(f"{candidate}: {e.strerror}")
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeRefused(f"{candidate} is not a regular file")
    if not os.access(real, os.X_OK):
        raise RuntimeRefused(f"{candidate} is not executable")
    if st.st_mode & stat.S_IWOTH or _others_write(os.path.dirname(real)):
        raise RuntimeRefused(f"{candidate} (or its folder) is writable by every user of this machine -- refused")
    return real


def _release_candidates(folder: str) -> List[str]:
    out = []
    for root, dirs, files in os.walk(folder):        # os.walk does not follow symlinked folders
        depth = root[len(folder):].count(os.sep)
        if depth >= RELEASE_DEPTH:
            dirs[:] = []
        dirs.sort()
        for name in (SERVER, SERVER + ".exe"):
            if name in files:
                out.append(os.path.join(root, name))
    return out


def find_server(folder: str, source: str) -> str:
    """The real path of the llama-server in `folder` (own build: build/bin/, bin/ or the folder itself; a release:
    searched RELEASE_DEPTH levels deep), or RuntimeRefused saying why not."""
    folder = os.path.expanduser((folder or "").strip())
    if not os.path.isabs(folder):
        raise RuntimeRefused("name the folder by its absolute path")
    real = os.path.realpath(folder)
    if not os.path.isdir(real):
        raise RuntimeRefused(f"no such folder: {folder}")
    candidates = [os.path.join(real, rel) for rel in LAYOUTS]
    if source == "release":
        candidates += [c for c in _release_candidates(real) if c not in candidates]
    reasons = []
    for c in candidates:
        if not os.path.lexists(c):
            continue
        try:
            return _check(c, real)
        except RuntimeRefused as e:
            reasons.append(str(e))
    if reasons:
        raise RuntimeRefused("; ".join(reasons))
    where = ", ".join(LAYOUTS) if source != "release" else f"up to {RELEASE_DEPTH} levels deep"
    raise RuntimeRefused(f"no llama-server in {folder} (looked at {where})")


def folder_of(binary: str) -> str:
    """The folder a version is known by: <folder>/build/bin/llama-server, <folder>/bin/llama-server, else its own."""
    parts = os.path.normpath(binary).split(os.sep)
    if parts[-3:-1] == ["build", "bin"]:
        return os.sep.join(parts[:-3]) or os.sep
    if parts[-2:-1] == ["bin"]:
        return os.sep.join(parts[:-2]) or os.sep
    return os.path.dirname(binary) or os.sep


def runtime_id(folder: str, taken: Set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(os.path.normpath(folder))).strip("-.") or "llama.cpp"
    rid, n = base, 2
    while rid in taken:
        rid, n = f"{base}-{n}", n + 1
    return rid


def parse_version(text: str) -> Tuple[Optional[int], Optional[str]]:
    """`llama-server --version`: "version: 0.3.0-dev (build 13004, commit 5f1e2d3)" or "version: 12818 (a3869501)"."""
    s = text or ""
    m = re.search(r"\(build\s+(\d+),\s*commit\s+([0-9a-f]+)\)", s) or re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", s)
    return (int(m.group(1)), m.group(2)) if m else (None, None)


def backend_kind(names: Iterable[str], platform: str) -> str:
    """What it computes with, from the libraries beside the binary (a static build tells nothing: unknown)."""
    low = " ".join(n.lower() for n in names)
    for word, kind in (("ggml-cuda", "cuda"), ("ggml-hip", "rocm"), ("ggml-vulkan", "vulkan"),
                       ("ggml-metal", "metal"), ("ggml-sycl", "sycl")):
        if word in low:
            return kind
    if platform == "darwin":
        return "metal"
    return "cpu" if "ggml-cpu" in low else "unknown"


def runtime_for_binary(binary: str, runtimes: Sequence[Runtime]) -> Optional[Runtime]:
    """Which listed version a running llama-server (its command line's first word) is."""
    if not binary:
        return None
    real = os.path.realpath(binary)
    return next((r for r in runtimes if r.path == real), None)


# ------------------------------------------------------------------ why a load failed

@dataclass(frozen=True)
class Failure:
    kind: str     # unsupported (this version cannot run this model) | memory | mtp (its bundled MTP head) | other
    line: str     # the line that says so


_UNSUPPORTED = re.compile("|".join([
    r"unknown model architecture", r"unknown pre-?tokenizer", r"unknown tokenizer", r"unsupported tokenizer",
    r"invalid ggml type", r"unsupported tensor type", r"unknown tensor type", r"unknown projector type",
    r"unsupported projector", r"GGUF version \d+ is not supported", r"error loading model hyperparameters",
    r"key not found in model", r"wrong number of tensors", r"missing tensor", r"invalid argument:",
    r"unknown argument:",
]), re.IGNORECASE)
_MEMORY = re.compile("|".join([
    r"out of memory", r"cudaMalloc failed", r"failed to allocate", r"unable to allocate", r"bad_alloc",
    r"OutOfDeviceMemory", r"OutOfMemory", r"not enough memory", r"insufficient memory",
]), re.IGNORECASE)
_MTP = re.compile(r"failed to create MTP context", re.IGNORECASE)   # a bundled nextn head this build can't use
_ERRORISH = re.compile(r"error|failed|couldn't|cannot|unable|abort|exception", re.IGNORECASE)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LINE_MAX = 300


_STAMP = re.compile(r"^\d+\.\d+\.\d+\.\d+ [DIWE] ")      # llama-server's own "0.00.419.324 E " in front


def _clean(line: str) -> str:
    line = _STAMP.sub("", _ANSI.sub("", line).strip())
    return line[:LINE_MAX - 1] + "…" if len(line) > LINE_MAX else line


def classify_failure(log: str) -> Failure:
    """A failed load's llama-server output -> why. Memory first: a model that ran out of memory was loadable."""
    lines = [_clean(x) for x in (log or "").splitlines()]
    lines = [x for x in lines if x]
    for pattern, kind in ((_MEMORY, "memory"), (_UNSUPPORTED, "unsupported"), (_MTP, "mtp")):
        hit = next((x for x in lines if pattern.search(x)), None)
        if hit:
            return Failure(kind, hit)
    errorish = [x for x in lines if _ERRORISH.search(x) and not x.startswith("main: exiting")]
    return Failure("other", errorish[-1] if errorish else (lines[-1] if lines else ""))


# ------------------------------------------------------------------ speeds from llama-server's log

@dataclass(frozen=True)
class Run:
    prompt_n: int
    prompt_tps: float
    gen_n: int
    gen_tps: float


_PROMPT_LINE = re.compile(r"prompt eval time =\s*[\d.]+ ms /\s*(\d+) tokens .*?([\d.]+) tokens per second")
_EVAL_LINE = re.compile(r"(?:^|\|)\s*eval time =\s*[\d.]+ ms /\s*(\d+) tokens .*?([\d.]+) tokens per second")
MIN_PROMPT_TOKENS = 64        # fewer: the figure is mostly overhead
MIN_GEN_TOKENS = 32


def parse_timings(text: str) -> List[Run]:
    runs, prompt = [], None
    for line in (text or "").splitlines():
        m = _PROMPT_LINE.search(line)
        if m:
            prompt = (int(m.group(1)), float(m.group(2)))
            continue
        m = _EVAL_LINE.search(line)
        if m and prompt is not None:
            runs.append(Run(prompt[0], prompt[1], int(m.group(1)), float(m.group(2))))
            prompt = None
    return runs


def useful_speeds(run: Run) -> Tuple[Optional[float], Optional[float]]:
    return (run.prompt_tps if run.prompt_n >= MIN_PROMPT_TOKENS else None,
            run.gen_tps if run.gen_n >= MIN_GEN_TOKENS else None)


# ------------------------------------------------------------------ the compatibility book

LOAD_OUTCOMES = ("ok", "unsupported")
KEEP_SAMPLES = 5


def model_key(path: str, size: int) -> str:
    """A model's identity: its file name and size (a re-downloaded, changed file is another model)."""
    return f"{os.path.basename(path)}|{int(size)}"


class Book:
    """Per model (model_key) and version id: {load: ok|unsupported, error, at, speeds: {card: {prompt: [...],
    gen: [...], at}}, probe: {...}}. Only what says something about the version is kept."""

    def __init__(self, data: Any):
        models = data.get("models") if isinstance(data, dict) else None
        self.models: Dict[str, Dict[str, Dict[str, Any]]] = {
            k: {r: dict(e) for r, e in v.items() if isinstance(e, dict)}
            for k, v in (models.items() if isinstance(models, dict) else []) if isinstance(v, dict)}

    def to_json(self) -> Dict[str, Any]:
        return {"models": self.models}

    def _entry(self, key: str, rid: str) -> Dict[str, Any]:
        return self.models.setdefault(key, {}).setdefault(rid, {})

    def entries(self, key: str) -> Dict[str, Dict[str, Any]]:
        return self.models.get(key, {})

    def record_load(self, key: str, rid: str, outcome: str, error: Optional[str], now: float) -> None:
        if outcome not in LOAD_OUTCOMES:
            raise ValueError(f"only {LOAD_OUTCOMES} say something about a version, not {outcome!r}")
        e = self._entry(key, rid)
        e.update(load=outcome, error=error if outcome != "ok" else None, at=now)

    def record_speed(self, key: str, rid: str, card: str, prompt: Optional[float], gen: Optional[float],
                     now: float) -> None:
        if prompt is None and gen is None:
            return
        s = self._entry(key, rid).setdefault("speeds", {}).setdefault(card, {"prompt": [], "gen": []})
        for name, value in (("prompt", prompt), ("gen", gen)):
            if value is not None:
                s[name] = (list(s.get(name) or []) + [round(float(value), 2)])[-KEEP_SAMPLES:]
        s["at"] = now

    def record_probe(self, key: str, rid: str, result: Mapping[str, Any], now: float) -> None:
        e = self._entry(key, rid)
        e["probe"] = {**result, "at": now}
        if result.get("loaded"):
            e.update(load="ok", error=None, at=now)
        elif result.get("failure") == "unsupported":
            e.update(load="unsupported", error=result.get("error"), at=now)

    def summary(self, key: str) -> Dict[str, Dict[str, Any]]:
        """For the dashboard: speeds as medians of the kept runs."""
        out = {}
        for rid, e in self.entries(key).items():
            speeds = {}
            for card, s in (e.get("speeds") or {}).items():
                p, g = s.get("prompt") or [], s.get("gen") or []
                speeds[card] = {"prompt": statistics.median(p) if p else None,
                                "gen": statistics.median(g) if g else None,
                                "runs": max(len(p), len(g)), "at": s.get("at")}
            out[rid] = {"load": e.get("load"), "error": e.get("error"), "at": e.get("at"),
                        "speeds": speeds, "probe": e.get("probe")}
        return out


# ------------------------------------------------------------------ which version a load uses

@dataclass(frozen=True)
class Choice:
    runtime: str
    reason: str      # pinned | default | known-good | newest-untried | default-anyway
    note: str = ""


def _by_newest(runtimes: Sequence[Runtime]) -> List[Runtime]:
    return sorted(runtimes, key=lambda r: (r.build is not None, r.build or 0), reverse=True)


def choose(key: str, name: str, runtimes: Sequence[Runtime], default: str, pins: Mapping[str, str],
           book: Book) -> Optional[Choice]:
    """The owner's choice for this model (by file name) > the default unless known not to run it > the newest version
    known to run it > the newest version not yet tried with it (once) > the default anyway. None: no version at all."""
    if not runtimes:
        return None
    ids = [r.id for r in runtimes]
    note = ""
    pin = pins.get(name)
    if pin in ids:
        return Choice(pin, "pinned")
    if pin:
        note = f"the chosen version {pin} is no longer listed"
    if default not in ids:
        default = ids[0]
    entries = book.entries(key)
    if (entries.get(default) or {}).get("load") != "unsupported":
        return Choice(default, "default", note)
    good = [r for r in _by_newest(runtimes) if (entries.get(r.id) or {}).get("load") == "ok"]
    if good:
        return Choice(good[0].id, "known-good", note)
    newest = _by_newest(runtimes)[0]
    if newest.id != default and not (entries.get(newest.id) or {}).get("load"):
        return Choice(newest.id, "newest-untried", note)
    return Choice(default, "default-anyway", note or "no listed version is known to run it")


def fallback(key: str, name: str, failed: str, runtimes: Sequence[Runtime], default: str, pins: Mapping[str, str],
             book: Book) -> Optional[Choice]:
    """After `failed` could not run the model for a version reason (already in the book): the one other version to try
    within the same request, or None. Never when the owner chose the version for this model."""
    if pins.get(name) in [r.id for r in runtimes]:
        return None
    c = choose(key, name, runtimes, default, pins, book)
    if c is None or c.runtime == failed or c.reason not in ("known-good", "newest-untried"):
        return None
    return c
