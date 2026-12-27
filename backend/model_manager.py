"""Model lifecycle: load, unload, GPU routing, keep-alive, process scanning."""
import asyncio
import glob
import json
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import time
import struct
from typing import Any, Dict, List, Optional, Tuple

import httpx
import psutil
from fastapi import HTTPException
from backend import gpu_split
from backend.gpu_ids import ALL_GPUS, from_visible_devices, visible_devices, visible_devices_list
from backend.header_cache import HeaderCache
from backend.procs import processes

from backend.config import LLAMA_SERVER_BIN, LOGS_DIR, MODEL_DIRS, DEFAULT_PARALLEL, DEFAULT_CHAT_MODEL, DEFAULT_CTX_SIZE
from backend.config import PROMPT_STATES_DIR
from backend.response_processing import (
    estimate_kv_overhead_mb,
    gguf_context_length,
    gguf_has_bundled_mtp,
    gguf_has_bundled_vision,
    is_loadable_gguf,
    draft_flags,
    is_draft_head,
)
from backend.state import state
from backend import httpclient

logger = logging.getLogger("ai-serve-ui.model_manager")

# Per-model asyncio locks to prevent concurrent load races.
_model_load_locks: Dict[str, asyncio.Lock] = {}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def get_upstream_error_detail(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            err_json = exc.response.json()
            if isinstance(err_json, dict):
                error_obj = err_json.get("error")
                if isinstance(error_obj, dict):
                    msg = error_obj.get("message")
                    if msg:
                        return msg
                elif error_obj:
                    return str(error_obj)
                detail = err_json.get("detail")
                if detail:
                    if isinstance(detail, list):
                        return "; ".join(
                            str(d.get("msg", d)) if isinstance(d, dict) else str(d)
                            for d in detail
                        )
                    return str(detail)
            elif isinstance(err_json, str):
                return err_json
        except Exception:
            pass
        if exc.response.text:
            return exc.response.text.strip()
        return f"HTTP {exc.response.status_code}: {exc.response.reason_phrase}"
    return str(exc)


class LoadWatch:
    """How long a starting llama-server may take (2026-10-24, found by Novel-App: a cold 11.5 GB file took 240 s
    just to read from disk, and the old fixed 60 s gave up every time). Wait as long as the load makes progress
    (the process writes its log, or reads at least MIN_READ_BYTES from disk); give up after STALL_S without any,
    or MAX_S in all. A trickle of reads is no progress (2026-10-26: the external SSD reset over USB every ~40 s and
    let a few MB through after each reset, which kept the old any-change rule waiting for minutes)."""
    STALL_S = 60
    MAX_S = 20 * 60
    MIN_READ_BYTES = 256 * 1024 * 1024   # a healthy disk -- even USB 2.0 -- reads this in well under 60 s

    def __init__(self, now: float):
        self.start = self.last_change = now
        self.read = self.log = None       # figures at the last counted progress
        self.latest_read = None
        self.disk_stalled = False         # gave up while reads still trickled in

    def elapsed(self, now: float) -> int:
        return int(now - self.start)

    def verdict(self, now: float, progress) -> Optional[str]:
        """None = keep waiting; else why to give up. `progress` = (bytes read, log size) or None = unknown."""
        if progress is not None:
            read, log = progress
            if self.read is None or log != self.log or read - self.read >= self.MIN_READ_BYTES:
                self.read, self.log, self.last_change = read, log, now
            self.latest_read = read
        if now - self.start >= self.MAX_S:
            return f"did not become ready within {self.elapsed(now)}s"
        if now - self.last_change >= self.STALL_S:
            trickle = (self.latest_read or 0) - (self.read or 0)
            if trickle > 0:
                self.disk_stalled = True
                return (f"did not become ready: disk reads stalled -- only {trickle // 1_000_000} MB read in "
                        f"{int(now - self.last_change)}s ({self.elapsed(now)}s in all)")
            return (f"did not become ready: no loading progress for {int(now - self.last_change)}s "
                    f"({self.elapsed(now)}s in all)")
        return None


def _load_progress(pid: int, log_path: str):
    """Bytes the process (and its children) read from storage + its log's size -- grows while a model loads."""
    total = 0
    try:
        p = psutil.Process(pid)
        for q in [p] + p.children(recursive=True):
            try:
                total += q.io_counters().read_bytes
            except (psutil.Error, AttributeError):
                pass
    except psutil.Error:
        pass
    try:
        log_size = os.path.getsize(log_path)
    except OSError:
        log_size = 0
    return (total, log_size)


def _tail_log_file(path: str, n: int = 20) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:]).strip()
    except Exception:
        return ""


def check_model_file_exists(path: str, label: str) -> None:
    """Raise a clear, actionable HTTPException if `path` doesn't resolve to a real
    file -- rather than letting a missing file fall through silently (get_model_size_mb()
    already swallows this into a 0.0 that skips the VRAM check below entirely) and
    surface only much later as an opaque "llama-server crashed during startup" plus a
    raw llama.cpp stderr line once actually spawned.

    Specifically distinguishes a *dangling symlink* from an outright missing path: this
    project's own models_dir can (and does, per a relocation reported by another local
    Claude session working on model storage) contain symlinks pointing at an external/
    removable drive (e.g. large GGUFs moved off a nearly-full disk onto a USB SSD)
    -- os.path.exists() on the *symlink itself* returns False whenever that drive isn't
    currently mounted, identically to a genuinely deleted file, so the two need to be
    told apart in the message or "is the drive unplugged?" would never occur to someone
    debugging a plain typo'd path, and vice versa.
    """
    from fastapi import HTTPException

    if os.path.exists(path):
        return
    if os.path.islink(path):
        try:
            target = os.readlink(path)
        except OSError:
            target = None
        detail = (
            f"{label} not found: {path} -- this is a symlink"
            + (f" pointing at '{target}'" if target else "")
            + " that doesn't currently resolve. If it points at an external/removable "
              "drive (e.g. a model relocated off a full local disk), check that the "
              "drive is mounted and try again."
        )
    else:
        detail = f"{label} not found: {path}"
        if not os.path.isabs(path):
            detail += " (this is not an absolute path -- check it's correct and absolute)."
    raise HTTPException(status_code=400, detail=detail)


def get_model_size_mb(model_path: str) -> float:
    """Size on disk; a split model (`-00001-of-0000N.gguf`) with all its parts (backend/gguf_split.py)."""
    try:
        if os.path.exists(model_path):
            from backend.gguf_split import total_size
            return total_size(model_path) / (1024 * 1024)
    except Exception as e:
        logger.error(f"Error checking model size for {model_path}: {e}")
    return 0.0


_llamacpp_version_cache: Dict[str, Dict[str, Any]] = {}


def get_llamacpp_version(binary: Optional[str] = None) -> Dict[str, Any]:
    """Ask a llama-server binary for its build -- the default version's (backend/llamacpp_service.py) unless one is
    named. Cached per binary: the file on disk doesn't change without a rebuild."""
    if binary is None:
        from backend.llamacpp_service import RUNTIMES
        binary = RUNTIMES.default_binary()
    cached = _llamacpp_version_cache.get(binary)
    if cached is not None:
        return cached

    result = {"binary": binary, "build_number": None, "commit": None, "raw": None, "error": None}
    try:
        proc = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=5, env=llama_env(binary),
        )
        raw = (proc.stdout + proc.stderr).strip()
        result["raw"] = raw
        # llama.cpp's own --version output format has changed across builds:
        # older builds print "version: 9986 (91c631b21)"; newer ones print
        # "version: 0.3.0-dev (build 10665, commit ca3d5a3e1)". Either is parsed.
        from backend.llamacpp_runtimes import parse_version
        result["build_number"], result["commit"] = parse_version(raw)
    except Exception as e:
        result["error"] = str(e)

    _llamacpp_version_cache[binary] = result
    return result


def _model_files() -> List[Dict[str, str]]:
    models = []
    seen_paths: set = set()
    for directory in MODEL_DIRS:
        if not os.path.isdir(directory):
            continue
        files = glob.glob(os.path.join(directory, "**", "*.gguf"), recursive=True)
        for f in files:
            name = os.path.basename(f)
            abs_path = os.path.abspath(f)
            if (
                abs_path not in seen_paths
                and "mmproj" not in name.lower()
                and not is_draft_head(name)
                and is_loadable_gguf(name)
            ):
                models.append({"name": name, "path": abs_path})
                seen_paths.add(abs_path)
    return models


def _no_models():
    from fastapi import HTTPException
    return HTTPException(status_code=400, detail="No GGUF models found in configured directories.")


def is_auto(model_name: Optional[str]) -> bool:
    return not model_name or model_name.lower() in ("local-model", "default")


def _can_chat(path: str) -> bool:
    # reading models (NuExtract, *OCR*) are chat models by kind but answer documents, not chats
    if re.search(r"nuextract|ocr", os.path.basename(path), re.IGNORECASE):
        return False
    t = get_model_traits(path)
    # speech models (LFM3-Omni) talk, they aren't Auto's chat model (2026-12-03: one stays loaded after a conversation)
    return t is None or (t.get("kind") == "chat" and not t.get("speech"))


def _default_chat_path(models: List[Dict[str, str]]) -> str:
    # a symlink onto a drive that isn't mounted (2026-10-24: the external SSD after a reboot) can't be the
    # default -- a model asked for by name still resolves to it, for the "is the drive mounted?" message
    models = [m for m in models if not (os.path.islink(m["path"]) and not os.path.exists(m["path"]))] or models
    for m in models:
        if m["name"].lower() == DEFAULT_CHAT_MODEL.lower():
            return m["path"]
    tiny = re.compile(r"(^|[-_.])(i?q1|i?q2|i?q3)(_|\.|$)", re.IGNORECASE)   # too small to answer reliably
    for m in models:
        name_lower = m["name"].lower()
        if ("gemma" in name_lower and ("12b" in name_lower or "4" in name_lower) and not tiny.search(m["name"])
                and _can_chat(m["path"])):
            return m["path"]
    return next((m["path"] for m in models if _can_chat(m["path"])), models[0]["path"])


def _auto(models: List[Dict[str, str]]) -> Tuple[str, Optional[str]]:
    """'Auto' / 'default': (model to use, model to fall back to when it finds no room).
    A running instance that can chat (2026-10-20: with bge-m3 and a reranker running, Auto chats went to the
    reranker), an idle one first. When every running one is busy -- a request in flight or still loading --
    the default model is tried first and the busy one is the fallback (2026-12-03: the Playground's Auto chats
    waited minutes behind a benchmark on AREX-2's one slot)."""
    busy = None
    for port, info in list(state.managed_processes.items()):
        proc = info.get("process")
        if (proc and proc.poll() is None and not info.get("embedding") and not info.get("reranking")
                and not info.get("probe") and _can_chat(info["model"])):
            if info.get("active_requests", 0) <= 0 and not info.get("loading"):
                return info["model"], None
            busy = busy or info["model"]
    default = _default_chat_path(models)
    return default, (busy if busy and busy != default else None)


def auto_chat_paths() -> Tuple[str, Optional[str]]:
    """For the gateway: (try this, else queue behind this one) -- see _auto."""
    models = _model_files()
    if not models:
        raise _no_models()
    return _auto(models)


def resolve_model_path(model_name_or_path: Optional[str]) -> str:
    # a full path or a name is resolved also without any model here (2026-12-03: a start on a device and a request
    # routed to one failed with "No GGUF models found" on a machine without local models) -- only Auto needs them
    if model_name_or_path and os.path.isabs(model_name_or_path) and os.path.exists(model_name_or_path):
        return model_name_or_path
    models = _model_files()

    if is_auto(model_name_or_path):
        if not models:
            raise _no_models()
        first, busy = _auto(models)
        return busy or first     # alone (no fallback here): queueing behind a busy model beats a 507

    if os.path.isabs(model_name_or_path) and os.path.exists(model_name_or_path):
        return model_name_or_path

    for m in models:
        if (
            m["name"].lower() == model_name_or_path.lower()
            or os.path.basename(m["path"]).lower() == model_name_or_path.lower()
        ):
            return m["path"]

    for directory in MODEL_DIRS:
        full_path = os.path.join(directory, model_name_or_path)
        if os.path.exists(full_path):
            return os.path.abspath(full_path)

    return model_name_or_path


def scan_all_gguf_paths() -> List[str]:
    """Recursively list every .gguf file under MODEL_DIRS, once. Reused by the
    per-model MTP/mmproj matchers below so listing N models doesn't re-walk the
    directory tree O(N) times each — that quadratic blowup is what made /api/models
    take 17s+ with a few dozen models, and it blocks the whole event loop while it runs
    since these are synchronous filesystem calls.
    """
    paths: List[str] = []
    for directory in MODEL_DIRS:
        if not os.path.isdir(directory):
            continue
        paths.extend(
            os.path.abspath(f) for f in glob.glob(os.path.join(directory, "**", "*.gguf"), recursive=True)
        )
    return paths


def find_draft_model_path(model_path: str, all_gguf_paths: Optional[List[str]] = None) -> Optional[str]:
    """Find a draft head paired with a main model, e.g. mtp-gemma-4-12b-it.gguf pairs with
    gemma-4-12b-it-UD-Q4_K_XL.gguf, dflash-Nemotron-3.5-Bolt-E4B.gguf with Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
    (main model name starts with the draft's stem).
    Pass a pre-scanned all_gguf_paths (scan_all_gguf_paths()) when calling this for many
    models in a loop to avoid re-walking the directory tree each time.
    """
    main_stem = os.path.splitext(os.path.basename(model_path))[0].lower()
    paths = all_gguf_paths if all_gguf_paths is not None else scan_all_gguf_paths()

    for f in paths:
        name = os.path.basename(f)
        if not is_draft_head(name):
            continue
        draft_stem = os.path.splitext(name)[0].split("-", 1)[1].lower()
        if draft_stem and main_stem.startswith(draft_stem):
            return f
    return None


def find_gguf_by_name(model_name: str) -> Optional[str]:
    """Resolve a bare filename, stem, or fuzzy substring to an absolute .gguf path,
    searching every GGUF under MODEL_DIRS — main models, mmproj sidecars, and MTP draft
    heads alike. Unlike resolve_model_path() this has no "default model" fallback and
    doesn't exclude mmproj/draft files, since it's meant for ad hoc lookups (e.g. the
    header inspector) rather than picking a model to load.
    """
    name_lower = model_name.lower()
    candidates = scan_all_gguf_paths()

    for c in candidates:
        base = os.path.basename(c)
        if base.lower() == name_lower or os.path.splitext(base)[0].lower() == name_lower:
            return c
    for c in candidates:
        if name_lower in os.path.basename(c).lower():
            return c
    return None


# '<stem>-mmproj-<rest>': the rest may hold dots -- unsloth's Glimmer projector 'mmproj-Muse-Glimmer-1.5-30B-Q4_K_M'
# is saved as '<model stem>-mmproj-Muse-Glimmer-1.5-30B-Q4_K_M' (backend/hf_models._mmproj_name); the stem is what
# comes before the first '-mmproj' (reported from a Mac 2026-12-19: '1.5' left Glimmer without vision)
_MMPROJ_STEM_RE = re.compile(r'^(?:mmproj-(.+)|(.+?)-mmproj(?:-.*)?)$', re.IGNORECASE)


def find_mmproj_path(model_path: str, all_gguf_paths: Optional[List[str]] = None) -> Optional[str]:
    """Find a vision projector (mmproj) sidecar paired with a main model. Handles both
    naming conventions seen in the wild: '<stem>-mmproj-<quant>.gguf' (e.g.
    gemma-4-12b-it-mmproj-F32.gguf) and 'mmproj-<stem>.gguf' (e.g.
    mmproj-gemma-4-12b-it-qat-q4_0.gguf), matching whichever candidate stem is the
    longest prefix of the main model's filename to prefer the most specific pairing.
    Pass a pre-scanned all_gguf_paths (scan_all_gguf_paths()) when calling this for many
    models in a loop to avoid re-walking the directory tree each time.
    """
    main_stem = os.path.splitext(os.path.basename(model_path))[0].lower()
    paths = all_gguf_paths if all_gguf_paths is not None else scan_all_gguf_paths()

    best_match = None
    best_len = -1
    for f in paths:
        name = os.path.basename(f)
        if "mmproj" not in name.lower():
            continue
        stem = os.path.splitext(name)[0]
        m = _MMPROJ_STEM_RE.match(stem)
        if not m:
            continue
        candidate_stem = (m.group(1) or m.group(2)).lower()
        if candidate_stem and main_stem.startswith(candidate_stem) and len(candidate_stem) > best_len:
            best_match = f
            best_len = len(candidate_stem)
    return best_match


def _header_cache_file() -> str:
    from backend.config import _PROJECT_DIR
    return os.environ.get("MODEL_HEADER_CACHE_FILE") or os.path.join(_PROJECT_DIR, "model_header_cache.json")


# What each model's header says, kept on disk by path + size + mtime (backend/header_cache.py): a restart starts
# with every known model answered instead of reading ~100 headers again (4-15 s). HEADER_CACHE.save() after lists.
HEADER_CACHE = HeaderCache(_header_cache_file())


def get_bundled_flags(path: str) -> tuple:
    """Cached (mtp_bundled, vision_bundled) for a model — both require a full header
    scan (skipping past whatever the tokenizer vocab array turns out to be) which,
    across a few dozen models on every /api/models call, was the entire reason that
    endpoint took 15s+. Kept in HEADER_CACHE: edited/replaced files are re-scanned
    automatically, unchanged ones are free -- also after a restart.
    """
    flags = HEADER_CACHE.get(path, "bundled", lambda: [gguf_has_bundled_mtp(path), gguf_has_bundled_vision(path)])
    return tuple(flags)


DECISION_BATCH = 8192


def get_model_traits(path: str) -> Optional[Dict[str, Any]]:
    """Cached kind (chat/embedding/rerank/base), architecture and thinking support from the GGUF header
    (backend/llm_catalog.py), kept in HEADER_CACHE like get_bundled_flags. None if unreadable."""
    from backend.llm_catalog import traits
    from backend.response_processing import read_gguf_header
    if not os.path.exists(path):
        return None

    def read():
        try:
            return traits(read_gguf_header(path, full_keys=("tokenizer.chat_template",))["metadata"],
                          os.path.basename(path))
        except (OSError, ValueError, struct.error):
            return None
    result = HEADER_CACHE.get(path, "traits7", read)   # 4: + layers (gpu_split.py), effort_off; 5: thinking_control; 6: effort_off lowest level (Glimmer); 7: effort_levels, effort_numeric, reads_effort
    return result


def speech_flags(model_traits: Optional[Dict[str, Any]]) -> List[str]:
    """A speech-to-speech model (LFM3-Omni) isn't trained to reason: llama.cpp's server README says to run it with
    --reasoning off so its turns open with an empty think block (2026-11-03)."""
    return ["--reasoning", "off"] if (model_traits or {}).get("speech") else []


_context_length_cache: Dict[str, tuple] = {}  # path -> ((mtime, size), context_length)


def get_context_length(path: str) -> Optional[int]:
    """Cached trained context length for a model (see gguf_context_length) -- same
    (mtime, size) cache-key convention as get_bundled_flags above, so a few dozen models
    on every /api/models call stays cheap after the first scan."""
    try:
        st = os.stat(path)
        cache_key = (st.st_mtime, st.st_size)
    except OSError:
        cache_key = None

    if cache_key is not None:
        cached = _context_length_cache.get(path)
        if cached and cached[0] == cache_key:
            return cached[1]

    result = gguf_context_length(path)
    if cache_key is not None:
        _context_length_cache[path] = (cache_key, result)
    return result


def find_active_model_port(model_name: Optional[str] = None) -> Optional[int]:
    if model_name:
        for port, info in list(state.managed_processes.items()):
            proc = info.get("process")
            if proc and proc.poll() is None:
                active_name = os.path.basename(info["model"]).lower()
                if model_name.lower() in active_name or active_name in model_name.lower():
                    return port
    for port, info in list(state.managed_processes.items()):
        proc = info.get("process")
        if proc and proc.poll() is None:
            return port
    return None


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _detect_apple_gpu_used_mb() -> Optional[int]:
    """Best-effort GPU-attributable memory usage on Apple Silicon, sourced from
    ioreg's IOAccelerator "PerformanceStatistics" dict ("In use system memory",
    bytes) -- the same source community GPU monitors (asitop, mactop, stats.app)
    read for a per-process-free equivalent of nvidia-smi's memory.used, without
    needing sudo (unlike `powermetrics --samplers gpu_power`).

    NOT verified live -- this machine is confirmed NVIDIA-only (see CLAUDE.md),
    so there is no Apple hardware here to test against. Written from documented/
    community-confirmed ioreg key names, not reproduced firsthand; the exact key
    has reportedly shifted across macOS versions. Must be confirmed live on real
    Apple Silicon before this is trusted over the psutil fallback it silently
    degrades to on any parse failure -- returns None (never raises) so the caller
    always has a working value either way.
    """
    try:
        output = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
            encoding="utf-8", stderr=subprocess.DEVNULL,
        )
        match = re.search(r'"In use system memory"\s*=\s*(\d+)', output)
        if match:
            return int(match.group(1)) // (1024 * 1024)
    except Exception:
        pass
    return None


def apple_gpu_limit_mb(total_mb: int, wired_limit_mb: int = 0) -> int:
    """What Metal lets the GPU use on Apple Silicon (unified memory): `sysctl iogpu.wired_limit_mb` when the owner
    set one, else Apple's default recommendedMaxWorkingSetSize -- about 2/3 of the RAM up to 36 GB, 3/4 above.
    Ollama and LM Studio size models against this too, not against the RAM that happens to be unused."""
    if wired_limit_mb > 0:
        return min(wired_limit_mb, total_mb)
    return int(total_mb * (0.75 if total_mb > 36 * 1024 else 2 / 3))


def apple_gpu_free_mb(limit_mb: int, gpu_used_mb: Optional[int], available_mb: int) -> int:
    """Free GPU memory on unified memory: the Metal limit minus what the GPU already holds (ioreg). macOS
    compresses or pages out other apps' memory when the GPU needs it, so their RAM doesn't count against this.
    Without the ioreg figure, only the RAM that's unused right now (psutil `available`) -- the cautious old way."""
    if gpu_used_mb is None:
        return available_mb
    return max(0, limit_mb - gpu_used_mb)


def _apple_wired_limit_mb() -> int:
    try:
        out = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip() or 0) if out.returncode == 0 else 0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def llama_env(binary: Optional[str] = None) -> Dict[str, str]:
    """The environment for a llama-server: a prebuilt llama.cpp (installer, runtimes/) keeps its libraries next to
    the binary, so that folder goes first on the library path (harmless for a system install). `binary`: the
    version this server runs (backend/llamacpp_service.py), else LLAMA_SERVER_BIN."""
    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # numbers as nvidia-smi counts them (backend/gpu_ids.py)
    lib_dir = os.path.dirname(binary or LLAMA_SERVER_BIN)
    if lib_dir:
        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            env[var] = os.pathsep.join(p for p in (lib_dir, env.get(var, "")) if p)
    return env


async def fetch_gpu_status() -> Dict[str, Any]:
    """Return GPU metrics from nvidia-smi (or psutil fallback).
    Called by the /api/gpu/status route handler AND internally by model loading. Runs in a thread: nvidia-smi /
    ioreg take a moment, and on the loop they held up every request (2026-11-26, backend/loop_watch.py)."""
    return await asyncio.to_thread(_fetch_gpu_status_sync)


def _fetch_gpu_status_sync() -> Dict[str, Any]:
    if sys.platform == "darwin":
        try:
            mem = psutil.virtual_memory()
            total_mb = int(mem.total / (1024 * 1024))
            # Prefer GPU-attributable usage (ioreg) over whole-system RAM used --
            # unified memory means every unrelated process (browser, OS, ...) also
            # counts toward psutil's mem.used, which is a much noisier proxy for
            # "how much memory does the running model actually need" than nvidia-
            # smi's memory.used is on a discrete GPU. Falls back to the old
            # whole-system figure when ioreg is unavailable or unparseable (e.g. a
            # future macOS version renaming the key) -- see _detect_apple_gpu_used_mb
            # docstring for why this path isn't yet trusted as "confirmed live".
            gpu_used_mb = _detect_apple_gpu_used_mb()
            used_mb = gpu_used_mb if gpu_used_mb is not None else int(mem.used / (1024 * 1024))
            limit_mb = apple_gpu_limit_mb(total_mb, _apple_wired_limit_mb())
            return {
                "gpus": [{
                    "index": 0,
                    "name": "Apple Silicon (Unified Memory)",
                    "total": total_mb,
                    "gpu_limit_mb": limit_mb,
                    "used": used_mb,
                    "free": apple_gpu_free_mb(limit_mb, gpu_used_mb, int(mem.available / (1024 * 1024))),
                    "usage_percent": round((used_mb / total_mb) * 100, 1) if total_mb else 0.0,
                    "driver_version": None,
                    "memory_source": "ioreg_gpu" if gpu_used_mb is not None else "psutil_system_ram",
                }]
            }
        except Exception as e:
            return {"gpus": [], "error": f"Failed to get unified memory status: {e}"}

    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,uuid",
            "--format=csv,nounits,noheader",
        ]
        output = subprocess.check_output(cmd, encoding="utf-8")
        gpus = []
        for line in output.strip().split("\n"):
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "driver_version": parts[2],
                "total": int(parts[3]),
                "used": int(parts[4]),
                "free": int(parts[5]),
                "usage_percent": round((int(parts[4]) / int(parts[3])) * 100, 1),
                "uuid": parts[6] if len(parts) > 6 else None,   # names this card for good (backend/gpu_ids.py)
            })
        return {"gpus": gpus}
    except Exception as e:
        try:
            mem = psutil.virtual_memory()
            return {
                "gpus": [{
                    "index": 0,
                    "name": "System Memory (CPU Fallback)",
                    "total": int(mem.total / (1024 * 1024)),
                    "used": int(mem.used / (1024 * 1024)),
                    "free": int(mem.available / (1024 * 1024)),
                    "usage_percent": round(mem.percent, 1),
                    "driver_version": None,
                }]
            }
        except Exception:
            logger.error(f"Failed to get GPU status: {e}")
            return {"gpus": [], "error": str(e)}


_gpu_runtime_cache_by_vendor: Dict[str, Dict[str, Any]] = {}


def _detect_gpu_vendor(name: str) -> str:
    n = name.lower()
    if "nvidia" in n:
        return "nvidia"
    if "amd" in n or "radeon" in n:
        return "amd"
    if "intel" in n or "arc" in n or "iris" in n:
        return "intel"
    if "apple" in n:
        return "apple"
    if "system memory" in n or "cpu fallback" in n:
        return "cpu"
    return "unknown"


def _detect_nvidia_runtime() -> Dict[str, Any]:
    # The CUDA version a driver supports is only in nvidia-smi's plain banner output
    # ("CUDA Version: 12.2"), not exposed as a --query-gpu field.
    try:
        output = subprocess.check_output(["nvidia-smi"], encoding="utf-8", stderr=subprocess.DEVNULL)
        match = re.search(r"CUDA Version:\s*([\d.]+)", output)
        if match:
            return {"vendor": "nvidia", "kind": "cuda", "version": match.group(1)}
    except Exception:
        pass
    return {"vendor": "nvidia", "kind": "cuda", "version": None}


def _detect_amd_runtime() -> Dict[str, Any]:
    # The installed ROCm stack version is a plain text file ROCm itself writes.
    try:
        with open("/opt/rocm/.info/version", "r", encoding="utf-8") as f:
            version = f.read().strip()
        if version:
            return {"vendor": "amd", "kind": "rocm", "version": version}
    except Exception:
        pass
    try:
        output = subprocess.check_output(
            ["rocm-smi", "--showdriverversion"], encoding="utf-8", stderr=subprocess.DEVNULL
        )
        match = re.search(r"([\d.]+)", output)
        if match:
            return {"vendor": "amd", "kind": "rocm", "version": match.group(1)}
    except Exception:
        pass
    return {"vendor": "amd", "kind": "rocm", "version": None}


def _detect_intel_runtime() -> Dict[str, Any]:
    # No single ubiquitous CLI like nvidia-smi/rocm-smi for Intel; best-effort via
    # clinfo's OpenCL driver version reported under an Intel platform entry.
    try:
        output = subprocess.check_output(["clinfo"], encoding="utf-8", stderr=subprocess.DEVNULL)
        if "Intel" in output:
            match = re.search(r"Driver Version\s+([\d.]+)", output)
            if match:
                return {"vendor": "intel", "kind": "level_zero", "version": match.group(1)}
    except Exception:
        pass
    return {"vendor": "intel", "kind": "level_zero", "version": None}


def _detect_apple_runtime() -> Dict[str, Any]:
    return {"vendor": "apple", "kind": "metal", "version": platform.mac_ver()[0] or None}


_GPU_RUNTIME_DETECTORS = {
    "nvidia": _detect_nvidia_runtime,
    "amd": _detect_amd_runtime,
    "intel": _detect_intel_runtime,
    "apple": _detect_apple_runtime,
}


def get_gpu_runtime_for_name(gpu_name: str) -> Dict[str, Any]:
    """Look up the GPU compute runtime (CUDA/ROCm/Level Zero/Metal) for one GPU by its
    display name — sniffed per-GPU rather than once globally, so a mixed-vendor box
    (e.g. one NVIDIA + one AMD card) reports the correct stack for each card instead of
    one blanket guess. Each vendor's detector is cached in-process (doesn't change
    without a driver reinstall/reboot); "cpu"/"unknown" vendors short-circuit to a
    static null result without touching the cache.

    This is separate from the per-GPU `driver_version` in fetch_gpu_status() — that's
    the display driver, this is the compute runtime/toolkit version it exposes, which
    is what actually gates which CUDA/ROCm-built llama.cpp binary will run.
    """
    vendor = _detect_gpu_vendor(gpu_name)
    if vendor not in _GPU_RUNTIME_DETECTORS:
        return {"vendor": vendor, "kind": None, "version": None}

    if vendor not in _gpu_runtime_cache_by_vendor:
        _gpu_runtime_cache_by_vendor[vendor] = _GPU_RUNTIME_DETECTORS[vendor]()
    return _gpu_runtime_cache_by_vendor[vendor]


async def get_free_vram_for_gpu(gpu_id: int) -> int:
    try:
        status = await fetch_gpu_status()
        for g in status.get("gpus", []):
            if g["index"] == gpu_id:
                return g["free"]
    except Exception as e:
        logger.error(f"Error checking free VRAM for GPU {gpu_id}: {e}")
    return 0


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------

def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


# find_free_port() hands a port back to the OS the instant it closes the probe
# socket, before the caller has actually bound anything to it -- two callers
# asking within that gap can be handed the identical "free" port. The actual
# collision that matters in practice is between our own concurrent callers
# (two /api/start requests, or a dashboard start racing a gateway auto-load),
# not some unrelated third-party process; serializing the pick-and-register
# step under one lock and immediately checking/reserving the result in
# state.managed_processes (written before anything here awaits) closes that
# case, since every other caller checks the same dict before returning a port.
_port_alloc_lock = asyncio.Lock()


async def reserve_free_port() -> int:
    """Atomically pick a port no other in-flight start has already claimed.

    Registers a placeholder entry in state.managed_processes for the returned
    port -- the caller MUST overwrite it with the real process info (on
    success) or pop it (on failure) once done, or the port will look
    permanently occupied.
    """
    async with _port_alloc_lock:
        for _ in range(50):
            port = find_free_port()
            if port not in state.managed_processes:
                state.managed_processes[port] = {"process": None, "reserving": True}
                return port
        raise RuntimeError("Could not find a free port for a new llama-server instance")


def get_pid_on_port(port: int) -> Optional[int]:
    """Find PID of process listening on port."""
    for proc, pinfo in processes(["pid"]):
        try:
            for conn in proc.connections(kind="inet"):
                if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
                    return pinfo["pid"]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return None


def kill_process_on_port(port: int):
    """Kill the llama-server process on this port. Skips non-llama-server processes."""
    for proc, pinfo in processes(["pid", "name", "cmdline"]):
        try:
            for conn in proc.connections(kind="inet"):
                if conn.laddr.port == port:
                    cmdline = pinfo.get("cmdline") or []
                    is_llama = any("llama-server" in os.path.basename(part) for part in cmdline if part)
                    if is_llama:
                        logger.info(f"Killing llama-server PID {pinfo['pid']} on port {port}")
                        proc.terminate()
                        proc.wait(timeout=2)
                    else:
                        logger.warning(
                            f"Port {port} occupied by non-llama process "
                            f"PID {pinfo['pid']} ({pinfo['name']}); skipping kill"
                        )
                    break
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            pass


async def _reserve_for_load(gpu_id: Optional[int], preferred: int, need_mb: int, label: str):
    """Reserve `need_mb` with the GPU manager -- on the requested GPU, or the
    preferred (most free) one first, then the others. Returns (reservation, reason);
    (None, "") when the manager isn't usable, so the old capacity check decides."""
    from backend.cluster.local import MANAGER
    try:
        if gpu_id is not None:
            candidates = [gpu_id]
        else:
            gpus = (await fetch_gpu_status()).get("gpus", [])
            candidates = [preferred] + [g["index"] for g in sorted(gpus, key=lambda g: g["free"], reverse=True)
                                        if g["index"] != preferred]
        reasons = []
        for g in candidates:
            res, _, reason = await MANAGER.reserve(g, need_mb, f"llm:{label}")
            if res is not None:
                return res, ""
            reasons.append(reason)
        return None, "; ".join(r for r in reasons if r)
    except HTTPException:
        raise  # e.g. 507: Strata holds the GPUs exclusively
    except Exception as e:  # the manager must never make a load fail on its own
        logger.warning(f"GPU manager unavailable: {e}")
        return None, ""


async def _reserve_split(need_mb: int, purpose: str, layers=None):
    """`gpu_id: "all"`: reserve each card's share (gpu_split.shares over what the cards can give) with the GPU
    manager, the leading card first; all or nothing. Returns (reservations, share, reason)."""
    from backend.cluster.local import MANAGER
    caps = gpu_split.capacities(await MANAGER.view())
    share = gpu_split.shares(need_mb, caps, layers)   # a looped model: the loop on the roomiest card
    if share is None:
        can = ", ".join(f"GPU {g} {mb}MB" for g, mb in sorted(caps.items())) or "no GPUs"
        if layers and layers.get("loop_start"):
            loop_mb = need_mb - round(need_mb * layers["loop_start"] / layers["physical"]) + gpu_split.OVERHEAD_MB
            return [], {}, (f"its loop and the layers after it ({loop_mb}MB) must fit one card -- split inside the "
                            f"loop, llama.cpp copies the weights every token; the cards can give {can} (busy, "
                            f"pinned and other programs' memory stays)")
        return [], {}, f"together the GPUs can give {can} (busy, pinned and other programs' memory stays)"
    got = []
    for g in gpu_split.order(share, layers):
        res, _, reason = await MANAGER.reserve(g, share[g], f"{purpose}+split")
        if res is None:
            for r in got:
                MANAGER.release(r.id)
            return [], {}, f"GPU {g} ({share[g]}MB): {reason}"
        got.append(res)
    return got, share, ""


async def stop_server_by_port(port: int):
    info = state.managed_processes.get(port)
    if info is not None:
        try:     # the speeds of its runs, for the version table (backend/llamacpp_service.py)
            from backend.llamacpp_service import RUNTIMES
            RUNTIMES.harvest(port, info)
        except Exception as e:
            logger.warning(f"Port {port}: could not read its speeds: {e}")
        proc = info.get("process")
        log_file = info.get("log_file")
        if info.get("keep_alive_task"):
            info["keep_alive_task"].cancel()
        if proc and proc.poll() is None:
            proc.terminate()
            for _ in range(20):
                if proc.poll() is not None:
                    break
                await asyncio.sleep(0.1)
            else:
                proc.kill()
        if log_file:
            try:
                log_file.close()
            except Exception:
                pass
        # Concurrent callers can race here (e.g. two unload requests for the same
        # port); pop with a default instead of del so the loser is a no-op, not a KeyError.
        state.managed_processes.pop(port, None)
        logger.info(f"Stopped server on port {port}")
    else:
        kill_process_on_port(port)


async def is_port_busy(port: int, info: Dict[str, Any]) -> bool:
    """Ground-truth busy check -- active_requests alone is NOT enough here.

    active_requests only counts calls this app itself mediated through the
    gateway (/v1/chat/completions, /api/chat/completions). A caller that
    started an instance via /api/start and then talks to its port directly
    (bypassing this app's gateway entirely -- confirmed live to be a real,
    common pattern: a client with its own model-lifecycle management calls
    /api/start once, then sends the actual inference traffic straight to the
    instance's own port for the rest of a long-running session) leaves
    active_requests permanently at 0 regardless of how busy the instance
    really is. Poll the instance's own /slots for ground truth instead --
    the same source get_status()'s own generating field already uses for
    this identical reason.

    Shared by reset_keep_alive() below (confirmed live: a keep-alive timer
    reset once at session start, then never touched again by a client whose
    actual request traffic bypasses the gateway, fired and killed a model out
    from under 14+ minutes of still-active direct-port traffic -- silent
    countdown, no real-activity check, exactly this gap) and dashboard.py's
    manual-stop endpoints (/api/stop, /api/models/unload*, /api/start's
    port-replace path), which need the identical check before killing
    anything on demand.
    """
    if info.get("active_requests", 0) > 0 or info.get("loading"):
        return True   # loading: /slots doesn't answer yet (2026-11-01 an unload_all killed a gateway load midway)
    try:
        async with httpclient.AsyncClient(timeout=0.5) as client:
            resp = await client.get(f"http://127.0.0.1:{port}/slots")
            if resp.status_code == 200:
                return any(slot.get("is_processing") for slot in resp.json())
    except Exception:
        pass
    return False


KEEP_ALIVE_POLL_S = 5.0
ORIGINS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "instance_origins.json")


def _read_origins() -> Dict[str, str]:
    try:
        with open(ORIGINS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def remember_origin(pid: int, origin: str) -> None:
    """Who started a llama-server ("gateway" / "api_start"), by PID, so adoption after a restart still knows
    (gitignored instance_origins.json; dead PIDs dropped on every write)."""
    data = {k: v for k, v in _read_origins().items() if k.isdigit() and psutil.pid_exists(int(k))}
    data[str(pid)] = origin
    try:
        with open(ORIGINS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError as e:
        logger.warning(f"Could not record instance origin: {e}")


def recall_origin(pid: int) -> Optional[str]:
    origin = _read_origins().get(str(pid))
    return origin if isinstance(origin, str) and psutil.pid_exists(pid) else None


DEFAULT_KEEP_ALIVE_S = 300
_last_ctx: Dict[str, int] = {}   # model path -> the context it last loaded with (a reload without ctx_size takes it)


def effective_keep_alive(requested: Optional[int], current: Optional[int]) -> int:
    """A request that names keep_alive gets exactly that; one that names none leaves a longer time standing, with the
    default as the floor (2026-12-10: Hermes Agent's requests set a 43200 s load back to 300 s, the model was unloaded
    in a pause and came back with the default context)."""
    if requested is not None:
        return requested
    return max(current or 0, DEFAULT_KEEP_ALIVE_S)


def remember_ctx(model_path: str, ctx_size: int) -> None:
    _last_ctx[os.path.abspath(model_path)] = ctx_size


def reload_ctx(model_path: str, ctx_size: Optional[int]) -> int:
    """The context for a new load: what the request asked for, else what this model last ran with, else the default."""
    return ctx_size or _last_ctx.get(os.path.abspath(model_path)) or DEFAULT_CTX_SIZE


def reset_keep_alive(port: int, keep_alive_seconds: Optional[int]):
    info = state.managed_processes.get(port)
    if not info:
        return
    keep_alive_seconds = effective_keep_alive(keep_alive_seconds, info.get("keep_alive"))
    if info.get("keep_alive_task"):
        info["keep_alive_task"].cancel()
    info["keep_alive"] = keep_alive_seconds

    async def _keep_alive_check():
        # Idle means idle for the whole keep-alive time: any poll that sees it busy (gateway requests or its own
        # /slots) starts the count over. 2026-11-01 it stopped model-bench's adopted Qwen3.8 at the first instant
        # between two trials (it used to wait only while busy, then stop at once).
        try:
            idle_since = time.monotonic()
            while time.monotonic() - idle_since < keep_alive_seconds:
                await asyncio.sleep(KEEP_ALIVE_POLL_S)
                if await is_port_busy(port, info):
                    idle_since = time.monotonic()
            logger.info(f"Keep-alive expired for model {info['model']} on port {port}. Unloading...")
            await stop_server_by_port(port)
        except asyncio.CancelledError:
            pass

    info["keep_alive_task"] = asyncio.create_task(_keep_alive_check())


class _AdoptedProcess:
    """Wraps a psutil.Process so an adopted instance satisfies the subset of
    subprocess.Popen's interface (.poll/.pid/.terminate/.kill/.wait) that
    managed_processes entries are read through everywhere else.

    psutil.Process has no .poll() at all -- every managed_processes entry
    started via Popen (get_or_load_model/_load_locked, /api/start) stores the
    real Popen object, but scan_existing_llama_servers() (run on every backend
    startup, adopting llama-server instances that survived a restart thanks to
    start_new_session=True) used to store the raw psutil.Process instead.
    Calling .poll() on that -- which /api/status, stop_server_by_port(), and
    the keep-alive checker all do unconditionally -- raised an uncaught
    AttributeError instead of reporting the instance's real liveness.
    """

    def __init__(self, proc: psutil.Process):
        self._proc = proc

    @property
    def pid(self):
        return self._proc.pid

    def poll(self) -> Optional[int]:
        try:
            if self._proc.is_running() and self._proc.status() != psutil.STATUS_ZOMBIE:
                return None
        except psutil.NoSuchProcess:
            return -1
        return 0

    def terminate(self):
        try:
            self._proc.terminate()
        except psutil.NoSuchProcess:
            pass

    def kill(self):
        try:
            self._proc.kill()
        except psutil.NoSuchProcess:
            pass

    def wait(self, timeout=None):
        try:
            self._proc.wait(timeout=timeout)
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            pass


def _foreign_ports() -> set:
    """Ports that belong to someone else's server: model servers the owner added (an Ollama, LM Studio or their own
    llama-server -- backend/plugins/external.py) and apps' ports. A llama-server there is theirs: never adopted, so
    never stopped by a keep-alive timer (found 2026-10-21: a hand-started llama-server on 1234, added as a model
    server, was adopted at a gateway restart and unloaded 5 min later)."""
    ports = set()
    try:
        from backend.plugins import external, registry
        ports |= {s.port for s in external.load(external.FILE)[0]}
        ports |= {m.port for m in registry._manifests()}
    except Exception as e:
        logger.warning(f"adoption: could not read model servers/apps ({e}) -- adopting by port only")
    return ports


def llm_adapters_name(path: str) -> str:
    from backend.llm_adapters import name_from_file
    return name_from_file(path)


def _runtime_id_of(cmd: List[str]) -> Optional[str]:
    try:
        from backend.llamacpp_service import RUNTIMES
        r = RUNTIMES.runtime_of_command(cmd)
        return r.id if r else None
    except Exception:
        return None


def scan_existing_llama_servers():
    logger.info("Scanning for existing llama-server processes...")
    foreign = _foreign_ports()
    for proc, pinfo in processes(["pid", "name", "cmdline"]):
        try:
            cmd = pinfo.get("cmdline")
            if not cmd:
                continue
            if not any("llama-server" in os.path.basename(part) for part in cmd if part):
                continue

            port = 8080
            model = None
            ctx_size = 32000
            n_gpu_layers = -1
            draft_model = None
            spec_type_value = ""
            pooling = None
            mmproj_path = None
            lora_paths: List[str] = []

            # GPU pinning is never a CLI flag here -- get_or_load_model()/dashboard.py's
            # /api/start both pin a GPU purely via a CUDA_VISIBLE_DEVICES env var on the
            # subprocess (model_manager.py's own "CUDA_VISIBLE_DEVICES={id} for port
            # {port}" log line is the only place this is recorded elsewhere). A prior
            # version of this loop searched cmd for "--gpu-id"/"--gpu_id", a flag
            # llama-server is never actually launched with -- confirmed live: it never
            # matched anything, so every adopted instance's gpu_id silently came back
            # None regardless of which GPU it was actually pinned to. Confirmed live
            # (2026-08-27) that psutil.Process.environ() correctly recovers it instead
            # (same-user process, readable via /proc/<pid>/environ). This mattered well
            # beyond a cosmetic /api/status field: _load_locked()'s existing-instance
            # reuse check matches on gpu_id when a caller supplies one, so a None here
            # made every already-adopted instance permanently unmatchable by any request
            # that specified gpu_id explicitly -- spawning a brand new, redundant
            # instance on the same physical GPU instead of reusing the adopted one.
            gpu_ids_spread = None
            try:
                gpu_id_env = proc.environ().get("CUDA_VISIBLE_DEVICES")
                gpu_id = from_visible_devices(gpu_id_env)   # a number, or the UUID we pin with now
                spread = gpu_split.devices_of(gpu_id_env) if gpu_id is None else []
                if len(spread) > 1:                          # spread over several cards (gpu_id "all")
                    gpu_id, gpu_ids_spread = spread[0], spread
            except Exception:
                gpu_id = None

            it = iter(cmd)
            for part in it:
                if part in ("--port", "-p"):
                    try:
                        port = int(next(it))
                    except Exception:
                        pass
                elif part in ("-m", "--model"):
                    try:
                        model = next(it)
                    except Exception:
                        pass
                elif part in ("-c", "--ctx-size", "--ctx_size"):
                    try:
                        ctx_size = int(next(it))
                    except Exception:
                        pass
                elif part in ("-ngl", "--n-gpu-layers", "--n_gpu_layers"):
                    try:
                        n_gpu_layers = int(next(it))
                    except Exception:
                        pass
                elif part in ("-md", "--spec-draft-model", "--model-draft"):
                    try:
                        draft_model = next(it)
                    except Exception:
                        pass
                elif part == "--spec-type":
                    try:
                        spec_type_value = next(it)
                    except Exception:
                        spec_type_value = ""
                elif part == "--pooling":
                    try:
                        pooling = next(it)
                    except Exception:
                        pooling = None
                elif part == "--mmproj":
                    try:
                        mmproj_path = next(it)
                    except Exception:
                        mmproj_path = None
                elif part in ("--lora", "--lora-scaled"):
                    try:
                        lora_paths += [x.rsplit(":", 1)[0] if part == "--lora-scaled" else x
                                       for x in next(it).split(",") if x]
                    except Exception:
                        pass

            embedding = "--embedding" in cmd or "--embeddings" in cmd
            reranking = "--reranking" in cmd or "--rerank" in cmd
            bundled_mtp = draft_model is None and "draft-mtp" in spec_type_value.split(",")

            if port in foreign:
                logger.info(f"Not adopting the llama-server on port {port}: it belongs to an added model server or an app")
                continue
            if model and port and port not in state.managed_processes:
                logger.info(
                    f"Adopting existing llama-server on port {port} "
                    f"(PID {proc.pid}, model {model}, ctx {ctx_size})"
                )
                state.managed_processes[port] = {
                    "process": _AdoptedProcess(proc),
                    "model": os.path.abspath(model),
                    "port": port,
                    "ctx_size": ctx_size,
                    "n_gpu_layers": n_gpu_layers,
                    "gpu_id": gpu_id,
                    "gpu_ids": gpu_ids_spread,
                    "keep_alive": 300,
                    "keep_alive_task": None,
                    "last_used": time.time(),
                    "active_requests": 0,
                    "origin": recall_origin(proc.pid) or "adopted",
                    "embedding": embedding,
                    "reranking": reranking,
                    "pooling": pooling,
                    "draft_model": os.path.abspath(draft_model) if draft_model else None,
                    "mtp_active": bool(draft_model) or bundled_mtp,
                    "mmproj_path": mmproj_path,
                    # the adapters it was started with, by id (only a gateway load switches them per request)
                    "adapters": [llm_adapters_name(x) for x in lora_paths] if "--lora-init-without-apply" in cmd else [],
                    # which llama.cpp version it runs, by its binary (None: one that isn't listed)
                    "runtime": _runtime_id_of(cmd),
                    "binary": cmd[0] if cmd else None,
                }
                # Confirmed live (2026-08-27): without this, an adopted instance never
                # gets a keep_alive_task at all -- the "keep_alive": 300 line above is
                # just a stored number, reset_keep_alive() is what actually schedules the
                # asyncio task that enforces it. A get_or_load_model() reuse hit later
                # calls reset_keep_alive() itself, but an adopted instance that's never
                # matched again (e.g. because a caller only ever requests a gpu_id the
                # adoption's own gpu_id parsing bug -- see above -- happened to make
                # unmatchable) would otherwise run forever with no expiry mechanism at
                # all, regardless of how long it actually sits idle.
                if state.managed_processes[port]["origin"] != "api_start":   # /api/start never sets an idle timer
                    reset_keep_alive(port, 300)
        except Exception as e:
            logger.error(f"Error parsing process {proc.pid}: {e}")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

async def get_or_load_model(
    model_path: str,
    gpu_id: Optional[int] = None,
    ctx_size: Optional[int] = None,   # None: any running context will do; a new load gets DEFAULT_CTX_SIZE
    threads: int = 8,
    n_gpu_layers: int = -1,
    keep_alive: int = 300,
    mmproj_path: Optional[str] = None,
    embedding: bool = False,
    draft_model_path: Optional[str] = None,
    use_mtp: bool = True,
    pooling: Optional[str] = None,
    reranking: bool = False,
    parallel: Optional[int] = None,
    adapter: Optional[str] = None,   # a LoRA adapter this request wants (backend/llm_adapters.py)
) -> int:
    abs_model = os.path.abspath(model_path)
    if abs_model not in _model_load_locks:
        _model_load_locks[abs_model] = asyncio.Lock()
    async with _model_load_locks[abs_model]:
        if mmproj_path is None and not (embedding or reranking):
            # a vision module next to the model (<stem>-mmproj-*.gguf) comes along, so image input works through the
            # gateway too -- before 2026-10-21 only OCR and a manual /api/start attached it, although the model
            # catalog already reported such models as vision-capable
            mmproj_path = find_mmproj_path(model_path)
        bundled_mtp = False
        if draft_model_path is None and use_mtp:
            draft_model_path = find_draft_model_path(model_path)
            if draft_model_path is None:
                bundled_mtp = gguf_has_bundled_mtp(model_path) and abs_model not in _MTP_UNUSABLE
        adapters: List[Any] = []
        if not (embedding or reranking):
            from backend import llm_adapters
            from backend.config import LORA_DIRS
            adapters, _ = await asyncio.to_thread(llm_adapters.for_model, model_path, LORA_DIRS)
        if adapter and adapter not in [a.name for a in adapters]:
            have = ", ".join(a.name for a in adapters) or "none"
            raise HTTPException(status_code=400, detail=f"No adapter {adapter!r} for {os.path.basename(model_path)} "
                                                        f"(adapters for it: {have}; see GET /v1/llm/models)")
        if adapters:
            from backend import llm_adapters
            adapters = llm_adapters.to_load(adapters, adapter)   # only the named one (memory), owner 2026-12-10
        # which llama.cpp version (backend/llamacpp_service.py): the owner's choice for this model, else the default
        # unless known not to run it, else one known to -- and once more with another when this one can't run it
        from backend.llamacpp_service import RUNTIMES
        pick = await RUNTIMES.pick_async(model_path)
        try:
            return await _load_locked(
                model_path, gpu_id, ctx_size, threads, n_gpu_layers, keep_alive, mmproj_path, embedding,
                draft_model_path, bundled_mtp, pooling, reranking, parallel, adapters, adapter, pick,
            )
        except LoadCrash as e:
            if e.failure.kind == "mtp" and bundled_mtp:
                # its GGUF carries nextn tensors this llama.cpp can't build an MTP context from (GLM-OCR,
                # 2026-12-25): load it plainly, and don't try MTP for it again until the gateway restarts
                _MTP_UNUSABLE.add(abs_model)
                logger.warning(f"{os.path.basename(model_path)}: bundled MTP head unusable ({e.failure.line}) -- "
                               f"loading without MTP")
                return await _load_locked(
                    model_path, gpu_id, ctx_size, threads, n_gpu_layers, keep_alive, mmproj_path, embedding,
                    draft_model_path, False, pooling, reranking, parallel, adapters, adapter, pick,
                )
            if e.failure.kind != "unsupported" or pick is None:
                raise
            nxt = await RUNTIMES.fallback_for(model_path, pick.runtime.id)
            if nxt is None:
                raise
            name = os.path.basename(model_path)
            logger.warning(f"llama.cpp {pick.runtime.label} can't run {name} ({e.failure.line}) -- trying "
                           f"{nxt.runtime.label} ({nxt.choice.reason})")
            from backend import events
            events.record("model", "{model}: llama.cpp {a} can't run it -- trying {b}", model=name,
                          a=pick.runtime.label, b=nxt.runtime.label)
            try:
                return await _load_locked(
                    model_path, gpu_id, ctx_size, threads, n_gpu_layers, keep_alive, mmproj_path, embedding,
                    draft_model_path, bundled_mtp, pooling, reranking, parallel, adapters, adapter, nxt,
                )
            except HTTPException as e2:
                raise HTTPException(status_code=e2.status_code, detail=(
                    f"llama.cpp {pick.runtime.label} can't run {name} ({e.failure.line}); with {nxt.runtime.label} "
                    f"it failed too: {e2.detail}"))


async def load_for_probe(model_path: str, runtime: Any, kind: str = "chat", ctx_size: int = 8192) -> int:
    """A load of its own for a probe (backend/llamacpp_service.py): this version, through the GPU manager like any
    load, never reusing a running instance and never reused by requests; the caller unloads it."""
    from backend.llamacpp_runtimes import Choice
    from backend.llamacpp_service import Pick
    embedding, reranking = kind == "embedding", kind == "rerank"
    mmproj = None if (embedding or reranking) else find_mmproj_path(model_path)
    draft = None if (embedding or reranking) else find_draft_model_path(model_path)
    bundled = bool(draft is None and not (embedding or reranking) and gguf_has_bundled_mtp(model_path))
    abs_model = os.path.abspath(model_path)
    lock = _model_load_locks.setdefault(abs_model, asyncio.Lock())
    async with lock:
        return await _load_locked(model_path, None, ctx_size, 8, -1, 3600, mmproj, embedding, draft, bundled, None,
                                  reranking, 1, [], None, Pick(runtime, Choice(runtime.id, "probe")), probe=True)


_MTP_UNUSABLE: set = set()      # models whose bundled MTP head failed to load (kept until restart)


class LoadCrash(HTTPException):
    """llama-server ended during its start; `failure` says why (backend/llamacpp_runtimes.py classify_failure):
    unsupported = this version can't run this model, memory, other."""

    def __init__(self, status_code: int, detail: str, failure: Any, runtime_id: Optional[str]):
        super().__init__(status_code=status_code, detail=detail)
        self.failure, self.runtime_id = failure, runtime_id


async def _load_locked(
    model_path: str,
    gpu_id: Optional[int],
    ctx_size: Optional[int],
    threads: int,
    n_gpu_layers: int,
    keep_alive: int,
    mmproj_path: Optional[str],
    embedding: bool,
    draft_model_path: Optional[str] = None,
    bundled_mtp: bool = False,
    pooling: Optional[str] = None,
    reranking: bool = False,
    parallel: Optional[int] = None,
    adapters: Optional[List[Any]] = None,   # llm_adapters.Adapter: loaded with the model, switched off
    adapter: Optional[str] = None,          # the one this request wants: the instance must have it
    pick: Optional[Any] = None,             # llamacpp_service.Pick: the llama.cpp version; None = by the rule
    probe: bool = False,                    # a probe's own instance: never reuses one, never reused
) -> int:
    from fastapi import HTTPException
    adapters = adapters or []

    # None -> DEFAULT_PARALLEL (1); 0 (either way) -> llama.cpp's own auto choice
    # (4 slots), recorded as 4 for the reuse comparison below.
    if parallel is None:
        parallel = DEFAULT_PARALLEL
    parallel = parallel if parallel and parallel > 0 else None

    # --reranking implies --embedding on llama-server's own side (common/arg.cpp
    # forces params.embedding=true when --reranking is passed) -- mirrored here so
    # our own state bookkeeping (the "Mode: Embedding" badge, /api/status) stays
    # truthful for reranker instances too, rather than relying on the C++ side effect.
    if reranking:
        embedding = True

    for port, info in list(state.managed_processes.items()):
        if probe or info.get("probe"):
            continue      # a probe's instance is its own (backend/llamacpp_service.py)
        if os.path.abspath(info["model"]) == os.path.abspath(model_path):
            if gpu_split.serves(gpu_id, info):   # a number: on that card alone; "all": a spread instance
                proc = info.get("process")
                if proc and proc.poll() is None:
                    existing_ctx = info.get("ctx_size") or 0
                    existing_parallel = info.get("parallel") or 4
                    wants_more = ((ctx_size is not None and ctx_size > existing_ctx)
                                  or (parallel or 4) > existing_parallel)
                    if adapter and adapter not in (info.get("adapters") or []):
                        # started before the adapter was there: reload an idle gateway instance with it; anything
                        # else is never restarted for an adapter
                        if (info.get("origin") != "gateway" or info.get("loading")
                                or await is_port_busy(port, info)):
                            raise HTTPException(status_code=409, detail=(
                                f"{os.path.basename(model_path)} runs on port {port} without the adapter {adapter!r} "
                                f"and can't be restarted now (busy, loading or not started by the gateway) -- try "
                                f"again when it is idle, or unload it"))
                        logger.info(f"Port {port} ({os.path.basename(model_path)}) has no adapter {adapter!r} -- "
                                    f"restarting it with its adapters")
                        await stop_server_by_port(port)
                        break
                    # Restart for a bigger context / more slots only an idle instance the gateway started itself.
                    # 2026-11-01: Novel-App's chats (no ctx_size -> the old default 32000) restarted model-bench's
                    # /api/start-ed Qwen3.8 (ctx 8192, driven on its own port, so no gateway requests in flight)
                    # twice, once while it loaded; model-bench's trials failed. Before that (OCR) a busy one was
                    # interrupted mid-document. Otherwise the running instance serves the request as it is.
                    if wants_more and (info.get("origin") != "gateway" or info.get("loading")
                                       or await is_port_busy(port, info)):
                        if ctx_size is not None and ctx_size > existing_ctx:
                            # an explicit context it can't hold: a load of our own, or the usual 507 when there's
                            # no room -- never squeezed into someone else's smaller instance (Novel-App, 2026-11-01)
                            logger.info(f"Port {port} ({os.path.basename(model_path)}) runs ctx {existing_ctx}, "
                                        f"{ctx_size} asked and it can't be restarted -- loading another instance")
                            continue
                        logger.info(
                            f"Not restarting port {port} ({os.path.basename(model_path)}, parallel "
                            f"{existing_parallel}, started by {info.get('origin') or 'adoption'}) for parallel "
                            f"{parallel or 4}: it isn't an idle gateway instance -- serving the request with it")
                    elif wants_more:
                        logger.info(
                            f"Requested ctx_size {ctx_size}/parallel {parallel or 4} exceeds running "
                            f"instance's {existing_ctx}/{existing_parallel} on port {port} for "
                            f"{model_path} -- restarting with the larger setting."
                        )
                        await stop_server_by_port(port)
                        break
                    info["last_used"] = time.time()
                    reset_keep_alive(port, keep_alive)
                    return port

    ctx_size = reload_ctx(model_path, ctx_size)
    remember_ctx(model_path, ctx_size)
    check_model_file_exists(model_path, "Model file")
    # Strata holding the GPUs is the GPU manager's call now (exclusive reservation): the
    # reservation below answers 507 while it runs or loads.
    if mmproj_path:
        check_model_file_exists(mmproj_path, "Vision module (mmproj) file")
    if draft_model_path:
        check_model_file_exists(draft_model_path, "MTP draft model file")

    split = gpu_id == ALL_GPUS
    if split and sys.platform == "darwin":
        raise HTTPException(status_code=400, detail='gpu_id "all" needs NVIDIA GPUs; this machine has one GPU')
    target_gpu_id = None if split else gpu_id
    if target_gpu_id is None and not split:
        try:
            status = await fetch_gpu_status()
            if status.get("gpus"):
                target_gpu_id = sorted(status["gpus"], key=lambda g: g["free"], reverse=True)[0]["index"]
            else:
                target_gpu_id = 0
        except Exception:
            target_gpu_id = 0

    from backend.gpu_share import ram_tables_mb
    model_size_mb = get_model_size_mb(model_path)
    if model_size_mb:
        model_size_mb = max(model_size_mb - ram_tables_mb(model_path), 0.0)     # tables llama.cpp keeps in RAM
    if model_size_mb and adapters:
        model_size_mb += sum(a.size_mb for a in adapters)
    # the drafter (-ngld all) and the picture part load onto the same card: Glimmer 1.5's are 1.9 + 2.1 GB, which the
    # reservation left out (reported from a Mac 2026-12-19; the GPU manager only learned them after a first load)
    if model_size_mb:
        model_size_mb += sum(get_model_size_mb(p) or 0.0 for p in (draft_model_path, mmproj_path) if p)
    # a model that fits its card only without the picture part: the picture part runs on the processor
    # (backend/mmproj_place.py; Glimmer IQ3_S + picture part ~16.0 GB on the 16 GB RTX 4060 Ti)
    mmproj_cpu = False
    if mmproj_path and model_size_mb and not split and sys.platform != "darwin":
        try:
            from backend.mmproj_place import on_cpu
            card = next((g for g in (await fetch_gpu_status()).get("gpus", []) if g["index"] == target_gpu_id), None)
            mm_mb = get_model_size_mb(mmproj_path) or 0.0
            if card and on_cpu(float(card.get("total") or 0),
                               model_size_mb + estimate_kv_overhead_mb(ctx_size, model_path), mm_mb):
                mmproj_cpu = True
                model_size_mb -= mm_mb
                logger.info(f"{os.path.basename(model_path)}: picture part on the processor -- with it the model does "
                            f"not fit GPU {target_gpu_id} ({card.get('total')} MB)")
        except Exception as e:  # noqa: BLE001 -- the rule failing leaves everything as before
            logger.debug(f"mmproj placement check skipped: {e}")
    free_vram = 0 if split else await get_free_vram_for_gpu(target_gpu_id)

    reservation = None
    reservations: List[Any] = []     # every card's share when spread (gpu_split.py)
    split_devices: List[int] = []
    split_share: Dict[int, int] = {}
    if split:
        need = (model_size_mb or 0) + estimate_kv_overhead_mb(ctx_size, model_path)
        layers = (get_model_traits(model_path) or {}).get("layers")
        reservations, split_share, why = await _reserve_split(int(need), f"llm:{os.path.basename(model_path)}@{ctx_size}",
                                                              layers)
        if not reservations:
            raise HTTPException(status_code=507, detail=f"No room to spread {os.path.basename(model_path)} over the "
                                                        f"GPUs (need {need:.0f}MB): {why}")
        split_devices = gpu_split.order(split_share, layers)
        target_gpu_id = split_devices[0]
    elif sys.platform != "darwin" and model_size_mb > 0:
        from backend.gpu_share import compute_allowance_mb
        required_free = model_size_mb + estimate_kv_overhead_mb(ctx_size, model_path) + compute_allowance_mb(model_size_mb)
        # Central GPU manager (backend/cluster/local.py): every load reserves its
        # memory -- unloading idle consumers of any kind (other LLMs, ComfyUI, TTS
        # engines, STT; least recently used first; never busy or pinned) if needed --
        # so two loads can't both count on the same free VRAM before either has
        # allocated it. Fast yes/no, no waiting (callers retry).
        # purpose per model *and* context size: the GPU manager learns needs per purpose (KV grows with ctx)
        reservation, why = await _reserve_for_load(gpu_id, target_gpu_id, int(required_free),
                                                   f"{os.path.basename(model_path)}@{ctx_size}")
        if reservation is not None:
            target_gpu_id = reservation.gpu
            reservations = [reservation]
        # refused by the manager (even if measured room exists: it may be promised to
        # a load in progress), or the manager is unusable and measured room is short
        if reservation is None and (why or free_vram < required_free):
            better_gpu = None
            better_gpu_free = 0
            try:
                status = await fetch_gpu_status()
                for g in status.get("gpus", []):
                    if g["index"] != target_gpu_id and g["free"] >= required_free:
                        if g["free"] > better_gpu_free:
                            better_gpu = g["index"]
                            better_gpu_free = g["free"]
            except Exception:
                pass

            if better_gpu is not None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        (f"No room on GPU {target_gpu_id}: {why}. " if why else
                         f"Not enough VRAM on GPU {target_gpu_id} ({free_vram}MB free, "
                         f"need {required_free:.0f}MB). ")
                        + f"Model could be loaded on GPU {better_gpu} ({better_gpu_free}MB free)."
                    ),
                )

            loaded_list = []
            for port, info in state.managed_processes.items():
                proc = info.get("process")
                if proc and proc.poll() is None:
                    loaded_list.append(
                        f"- {os.path.basename(info['model'])} on GPU {info.get('gpu_id')} "
                        f"(Port {port}, Active requests: {info.get('active_requests', 0)}, "
                        f"Last used: {round(time.time() - info.get('last_used', 0))}s ago)"
                    )
            raise HTTPException(
                status_code=507,
                detail=(
                    f"Insufficient VRAM on all GPUs (need {required_free:.0f}MB). "
                    + (f"GPU manager: {why}. " if why else "")
                    + f"Currently loaded:\n" + ("\n".join(loaded_list) or "None")
                ),
            )

    if (draft_model_path or bundled_mtp) and embedding:
        logger.warning(
            "MTP and --embedding are incompatible (crashes llama-server's pooling graph); "
            "disabling embedding mode since MTP speculative decoding was requested."
        )
        embedding = False
        reranking = False

    if pick is None:
        try:
            from backend.llamacpp_service import RUNTIMES
            pick = RUNTIMES.pick(model_path)
        except Exception as e:     # the version list must never make a load fail on its own
            logger.warning(f"llama.cpp versions: {e} -- using {LLAMA_SERVER_BIN}")
    binary = pick.runtime.path if pick is not None else LLAMA_SERVER_BIN
    runtime_id = pick.runtime.id if pick is not None else None

    port = await reserve_free_port()
    env = llama_env(binary)
    if split_devices:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices_list(split_devices)   # in order: CUDA's device 0 leads
        logger.info(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} (GPUs {split_devices}) for port {port}")
    elif target_gpu_id is not None and sys.platform != "darwin":
        env["CUDA_VISIBLE_DEVICES"] = visible_devices(target_gpu_id)   # the UUID: the same card in CUDA's order
        logger.info(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} (GPU {target_gpu_id}) for port {port}")

    cmd = [
        binary,
        "-m", model_path,
        "--port", str(port),
        "-c", str(ctx_size),
        "-t", str(threads),
        "-ngl", str(n_gpu_layers),
        "--host", "127.0.0.1",
        "--jinja",
    ]
    if pick is not None and pick.choice.reason != "default":
        logger.info(f"{os.path.basename(model_path)}: llama.cpp {pick.runtime.label} ({pick.choice.reason})")
    if embedding:
        cmd.append("--embedding")
    if reranking:
        cmd.append("--reranking")
    if pooling:
        cmd.extend(["--pooling", pooling])
    if mmproj_path:
        cmd.extend(["--mmproj", mmproj_path])
        if mmproj_cpu:
            cmd.append("--no-mmproj-offload")
        logger.info(f"Enabling vision module: {mmproj_path}" + (" (on the processor)" if mmproj_cpu else ""))
    if draft_model_path:
        cmd.extend(draft_flags(draft_model_path))
        logger.info(f"Enabling speculative decoding with draft head: {draft_model_path}")
    elif bundled_mtp:
        cmd.extend(["--spec-type", "draft-mtp"])
        logger.info(f"Enabling MTP speculative decoding using bundled nextn tensors in: {model_path}")
    # 1 slot unless the caller asked for more: llama.cpp otherwise auto-picks 4, which
    # costs single-stream speed on every model measured, most when the model nearly
    # fills the card (gemma-4-31B + MTP on the 3090: 17.7 -> 39.8 t/s decode;
    # gemma-4-12B on the 3090: +7% with MTP, +11% without; also ~0.6-1 GB less VRAM).
    # With 1 slot, concurrent requests queue inside llama-server.
    if parallel:
        cmd.extend(["-np", str(parallel)])
    # A decision model (d1, /v1/systemone) reads each question in ONE batch -- state and pictures must fit in it;
    # 8192 keeps the full 4096 tokens per picture (LiquidAI's d1 model card, 2026-10-30)
    if (get_model_traits(model_path) or {}).get("kind") == "decision":
        cmd.extend(["-b", str(DECISION_BATCH), "-ub", str(DECISION_BATCH)])
    cmd.extend(speech_flags(get_model_traits(model_path)))
    # warmed prompts kept across a restart, when switched on (backend/prompt_states.py): chat models only
    prompt_state_dir = None
    traits_kind = (get_model_traits(model_path) or {}).get("kind")
    if not embedding and not reranking and traits_kind not in ("decision", "embedding", "rerank"):
        from backend import prompt_states
        if prompt_states.enabled():
            import shutil
            try:
                prompt_state_dir = prompt_states.state_dir(PROMPT_STATES_DIR, model_path,
                                                           shutil.which(binary) or binary)
                os.makedirs(prompt_state_dir, mode=0o700, exist_ok=True)
                os.chmod(prompt_state_dir, 0o700)
                cmd.extend(["--slot-save-path", prompt_state_dir])
            except OSError as e:
                logger.warning(f"prompt states off for {os.path.basename(model_path)}: {e}")
                prompt_state_dir = None
    if split_devices:
        cmd.extend(gpu_split.flags(split_share, split_devices, (get_model_traits(model_path) or {}).get("layers")))
    if adapters:
        # all of them, switched off; a request switches one on with `lora` (ids in this order)
        from backend.llm_adapters import lora_flags
        cmd.extend(lora_flags(adapters))
        logger.info(f"LoRA adapters for {os.path.basename(model_path)}: {', '.join(a.name for a in adapters)}")

    try:
        log_file_path = os.path.join(LOGS_DIR, f"llama-server-{port}.log")
        log_file = open(log_file_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
        if reservations:
            from backend.cluster.local import MANAGER
            for r in reservations:
                MANAGER.confirm(r.id, proc.pid)  # now bound to this process (on each card it uses)
        remember_origin(proc.pid, "probe" if probe else "gateway")
        state.managed_processes[port] = {
            "process": proc,
            "log_file": log_file,
            "model": model_path,
            "port": port,
            "ctx_size": ctx_size,
            "threads": threads,
            "n_gpu_layers": n_gpu_layers,
            "gpu_id": target_gpu_id,
            "gpu_ids": split_devices or None,   # spread over these cards (gpu_split.py); the first leads
            "last_used": time.time(),
            "active_requests": 0,
            "origin": "gateway",
            "keep_alive": keep_alive,
            "keep_alive_task": None,
            "embedding": embedding,
            "reranking": reranking,
            "pooling": pooling,
            "draft_model": draft_model_path,
            "mtp_active": bool(draft_model_path) or bundled_mtp,
            "mmproj_path": mmproj_path,
            "parallel": parallel,
            "adapters": [a.name for a in adapters],   # llama-server's adapter ids, in order
            "loading": True,  # the GPU manager treats a loading instance as busy
            "runtime": runtime_id,                    # the llama.cpp version (backend/llamacpp_service.py)
            "runtime_reason": pick.choice.reason if pick is not None else None,
            "binary": binary,
            "probe": probe,
            "prompt_state_dir": prompt_state_dir,   # saved warm prompts (backend/prompt_states.py), None when off
        }

        ready = False
        crashed = False
        watch = LoadWatch(time.monotonic())
        while True:
            if proc.poll() is not None:
                crashed = True
                break
            await asyncio.sleep(1)
            try:
                async with httpclient.AsyncClient(timeout=0.5) as client:
                    resp = await client.get(f"http://127.0.0.1:{port}/health")
                    if resp.status_code == 200:
                        ready = True
                        break
            except Exception:
                pass
            if watch.verdict(time.monotonic(), _load_progress(proc.pid, log_file_path)):
                break
        elapsed = watch.elapsed(time.monotonic())

        if not ready:
            reason = "crashed during startup" if crashed else watch.verdict(time.monotonic(), None)
            log_tail = _tail_log_file(log_file_path)
            logger.error(f"Server on port {port} {reason}.")
            await stop_server_by_port(port)
            detail = f"llama-server {reason}."
            status = 500
            if not crashed and watch.disk_stalled:
                # the file's disk, not the request: say which one, and that a retry may work
                detail += (f" The model file ({os.path.realpath(model_path)}) is unreadable right now -- "
                           f"is the drive it lies on healthy and connected?")
                status = 503
            from backend.llamacpp_runtimes import Failure, classify_failure
            failure = classify_failure(_tail_log_file(log_file_path, 400)) if crashed else Failure("other", reason)
            if failure.kind == "unsupported" and pick is not None:
                # this version can't run this model: remembered, so the next load takes another (and the gateway
                # tries another one right away -- get_or_load_model)
                from backend.llamacpp_service import RUNTIMES
                RUNTIMES.record_load(model_path, pick.runtime.id, "unsupported", failure.line)
                detail = f"llama.cpp {pick.runtime.label} can't run this model ({failure.line}). " + detail
            if log_tail:
                detail += f" Last log lines:\n{log_tail}"
            raise LoadCrash(status, detail, failure, runtime_id)

        logger.info(f"Server ready on port {port} after {elapsed}s.")
        if pick is not None:
            from backend.llamacpp_service import RUNTIMES
            RUNTIMES.record_load(model_path, pick.runtime.id, "ok")
        if adapters:
            # llama.cpp b12818 applies them at 1.0 to requests without `lora` despite --lora-init-without-apply: off
            # by default, also for clients on its port (the gateway sends `lora` with every request anyway)
            try:
                async with httpclient.AsyncClient(timeout=10) as client:
                    await client.post(f"http://127.0.0.1:{port}/lora-adapters",
                                      json=[{"id": i, "scale": 0.0} for i in range(len(adapters))])
            except Exception as e:
                logger.warning(f"Port {port}: could not switch its adapters off by default: {e}")
        from backend import events
        if split_devices:
            events.record("model", "{model} loaded on GPUs {gpu} ({s} s)", model=os.path.basename(model_path),
                          gpu=" + ".join(str(g) for g in split_devices), s=elapsed)
        elif target_gpu_id is not None:
            events.record("model", "{model} loaded on GPU {gpu} ({s} s)", model=os.path.basename(model_path),
                          gpu=target_gpu_id, s=elapsed)
        else:
            events.record("model", "{model} loaded ({s} s)", model=os.path.basename(model_path), s=elapsed)
        state.managed_processes[port]["loading"] = False
        if reservations:
            # loaded: from now on its real, measured usage counts -- not the estimate
            # (the KV estimate is generous; a lingering reservation would block room)
            from backend.cluster.local import MANAGER
            for r in reservations:
                MANAGER.release(r.id)

        reset_keep_alive(port, keep_alive)
        return port

    except HTTPException:
        raise   # already says what went wrong, with its own status (a stalled disk is a 503)
    except Exception as e:
        from backend.cluster.local import MANAGER
        for r in reservations:
            if r.pid is None:
                MANAGER.release(r.id)  # Popen never ran -- give the room back now
        # If we never got past reserving the port (e.g. Popen itself raised),
        # state.managed_processes still holds the reservation placeholder --
        # drop it so the port doesn't look permanently occupied.
        if state.managed_processes.get(port, {}).get("reserving"):
            state.managed_processes.pop(port, None)
        logger.error(f"Failed to start llama-server: {e}")
        raise HTTPException(status_code=500, detail=str(e))
