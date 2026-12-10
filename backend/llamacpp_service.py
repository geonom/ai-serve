"""Several llama.cpp versions on this machine -- the I/O around the rules in backend/llamacpp_runtimes.py: which
versions there are (LLAMA_SERVER_BIN, prebuilt releases in runtimes/, folders the owner registered), the owner's
default and per-model choices (llamacpp_runtimes.json), what is known about each model on each version
(llamacpp_compat.json), the newest release as a hint, installing it on a click, and probing a model on a version.
Endpoints: backend/routers/llamacpp.py. Both files are gitignored state of this machine."""
from __future__ import annotations

import asyncio
import base64
import glob
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend import llamacpp_runtimes as L
from backend.config import LLAMA_SERVER_BIN, LLAMA_TOKENIZE_BIN, LOGS_DIR, RUNTIMES_DIR, _PROJECT_DIR

logger = logging.getLogger("ai-serve-ui.llamacpp")

CONFIG_FILE = os.getenv("LLAMACPP_RUNTIMES_FILE") or os.path.join(_PROJECT_DIR, "llamacpp_runtimes.json")
BOOK_FILE = os.getenv("LLAMACPP_COMPAT_FILE") or os.path.join(_PROJECT_DIR, "llamacpp_compat.json")
SUGGEST_GLOB = "~/llama.cpp*"        # own builds the owner keeps in the home folder (~/llama.cpp-b12818 ...)
DISCOVER_TTL_S = 10.0
RELEASE_TTL_S = 6 * 3600
RELEASE_RETRY_S = 600
LOG_READ_MAX = 4 << 20


@dataclass(frozen=True)
class Pick:
    runtime: L.Runtime
    choice: L.Choice


def _fetch_release() -> Dict[str, Any]:
    from installer.llamacpp import _release
    try:
        return _release()
    except SystemExit as e:          # the installer says "nothing found" this way
        raise RuntimeError(str(e))


def _short_gpu(name: str) -> str:
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "Intel(R) "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


class RuntimeService:
    def __init__(self, config_file: str, book_file: str, setting_bin: str, runtimes_dir: str,
                 suggest_glob: str = SUGGEST_GLOB, release_fetcher: Callable[[], Dict[str, Any]] = _fetch_release):
        self.config_file, self.book_file = config_file, book_file
        self.setting_bin, self.runtimes_dir, self.suggest_glob = setting_bin, runtimes_dir, suggest_glob
        self.release_fetcher = release_fetcher
        self._lock = threading.Lock()
        self._config: Optional[Dict[str, Any]] = None
        self._book: Optional[L.Book] = None
        self._found: Optional[List[L.Runtime]] = None
        self._found_at = 0.0
        self.problems: List[Dict[str, str]] = []           # registered folders that don't hold a usable version now
        self._versions: Dict[str, Tuple[Tuple[float, int], Optional[int], Optional[str], str]] = {}
        self.gpu_names: Dict[int, str] = {}
        self._log_offsets: Dict[Tuple[int, int], int] = {}
        self.release: Dict[str, Any] = {"tag": None, "build": None, "checked_at": 0.0, "error": None}
        self._release_task: Optional[asyncio.Task] = None
        self.install_job: Optional[Dict[str, Any]] = None
        self.probe_job: Optional[Dict[str, Any]] = None

    # ---------------------------------------------------------------- the owner's settings

    def config(self) -> Dict[str, Any]:
        if self._config is None:
            try:
                with open(self.config_file, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
            data = data if isinstance(data, dict) else {}
            self._config = {
                "folders": [x for x in data.get("folders") or [] if isinstance(x, str)],
                "hidden": [x for x in data.get("hidden") or [] if isinstance(x, str)],
                "default": data.get("default") if isinstance(data.get("default"), str) else None,
                "pins": {k: v for k, v in (data.get("pins") or {}).items() if isinstance(k, str) and isinstance(v, str)},
            }
        return self._config

    def _save_config(self) -> None:
        self._write(self.config_file, self.config())
        self._found_at = 0.0

    def book(self) -> L.Book:
        if self._book is None:
            try:
                with open(self.book_file, encoding="utf-8") as f:
                    self._book = L.Book(json.load(f))
            except (OSError, ValueError):
                self._book = L.Book({})
        return self._book

    def save_book(self) -> None:
        self._write(self.book_file, self.book().to_json())

    def _write(self, path: str, data: Any) -> None:
        with self._lock:
            tmp = f"{path}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=1, sort_keys=True)
                os.replace(tmp, path)
            except OSError as e:
                logger.warning(f"could not write {path}: {e}")

    # ---------------------------------------------------------------- which versions there are

    def _setting(self) -> Tuple[str, bool]:
        b = self.setting_bin
        if os.sep not in b:
            b = shutil.which(b) or b
        real = os.path.realpath(b) if os.sep in b else b
        return real, os.path.isfile(real) and os.access(real, os.X_OK)

    def runtimes(self, fresh: bool = False) -> List[L.Runtime]:
        """Every listed version: the setting's first, then the releases in runtimes/, then the owner's folders.
        Filesystem only (cheap, cached a few seconds); builds and commits from the version cache (`refresh`)."""
        now = time.monotonic()
        if fresh or self._found is None or now - self._found_at > DISCOVER_TTL_S:
            self._found, self._found_at = self._discover(), now
        out = []
        for r in self._found:
            v = self._versions.get(r.path)
            if v is not None:
                r = L.Runtime(id=r.id, path=r.path, folder=r.folder, source=r.source, build=v[1], commit=v[2],
                              backend=v[3], available=r.available)
            out.append(r)
        return out

    def _discover(self) -> List[L.Runtime]:
        cfg = self.config()
        hidden = set(cfg["hidden"])
        found: List[L.Runtime] = []
        taken: set = set()
        problems = []

        def add(path: str, folder: str, source: str, available: bool = True):
            if path in hidden or any(r.path == path for r in found):
                return
            rid = L.runtime_id(folder, taken)
            taken.add(rid)
            found.append(L.Runtime(id=rid, path=path, folder=folder, source=source, available=available))

        path, ok = self._setting()
        add(path, L.folder_of(path) if os.sep in path else path, "setting", ok)
        for d in sorted(glob.glob(os.path.join(self.runtimes_dir, "*"))):
            if os.path.basename(d).startswith(".") or not os.path.isdir(d):
                continue
            try:
                add(L.find_server(d, "release"), os.path.realpath(d), "release")
            except L.RuntimeRefused as e:
                problems.append({"folder": d, "error": str(e)})
        for d in cfg["folders"]:
            try:
                add(L.find_server(d, "build"), os.path.realpath(d), "build")
            except L.RuntimeRefused as e:
                problems.append({"folder": d, "error": str(e)})
        self.problems = problems
        return found

    def ensure_versions(self) -> None:
        """Ask each version for its build (`llama-server --version`), once per binary file -- blocking: in a thread."""
        for r in self.runtimes():
            if not r.available:
                continue
            try:
                st = os.stat(r.path)
            except OSError:
                continue
            stamp = (st.st_mtime, st.st_size)
            cached = self._versions.get(r.path)
            if cached is not None and cached[0] == stamp:
                continue
            try:
                out = subprocess.run([r.path, "--version"], capture_output=True, text=True, timeout=15,
                                     env=self.env_for(r.path))
                build, commit = L.parse_version(out.stdout + out.stderr)
            except (OSError, subprocess.SubprocessError) as e:
                logger.warning(f"llama.cpp {r.id}: --version failed: {e}")
                build, commit = None, None
            try:
                names = os.listdir(os.path.dirname(r.path))
            except OSError:
                names = []
            self._versions[r.path] = (stamp, build, commit, L.backend_kind(names, sys.platform))

    async def refresh(self) -> List[L.Runtime]:
        await asyncio.to_thread(self.ensure_versions)
        return self.runtimes()

    def get(self, rid: str) -> Optional[L.Runtime]:
        return next((r for r in self.runtimes() if r.id == rid), None)

    def default_id(self) -> Optional[str]:
        rts = self.runtimes()
        want = self.config()["default"]
        if want and any(r.id == want for r in rts):
            return want
        return rts[0].id if rts else None

    def default_runtime(self) -> Optional[L.Runtime]:
        rid = self.default_id()
        return self.get(rid) if rid else None

    def default_binary(self) -> str:
        r = self.default_runtime()
        return r.path if r else self.setting_bin

    @staticmethod
    def env_for(binary: str, base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """A prebuilt llama.cpp keeps its libraries next to the binary: that folder first on the library path."""
        env = dict(os.environ if base is None else base)
        lib_dir = os.path.dirname(binary)
        if lib_dir:
            for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
                env[var] = os.pathsep.join(p for p in (lib_dir, env.get(var, "")) if p)
        return env

    def suggestions(self) -> List[Dict[str, str]]:
        """Folders under the home folder that look like own builds and aren't listed yet (the owner adds them)."""
        listed = {r.path for r in self.runtimes()}
        out = []
        for d in sorted(glob.glob(os.path.expanduser(self.suggest_glob))):
            if not os.path.isdir(d):
                continue
            try:
                path = L.find_server(d, "build")
            except L.RuntimeRefused:
                continue
            if path not in listed:
                out.append({"folder": d, "name": os.path.basename(d)})
        return out

    # ---------------------------------------------------------------- the owner's changes

    def register(self, folder: str) -> L.Runtime:
        folder = os.path.expanduser((folder or "").strip())
        path = L.find_server(folder, "build")          # RuntimeRefused says why not
        cfg = self.config()
        if path in cfg["hidden"]:
            cfg["hidden"].remove(path)
        listed = next((r for r in self.runtimes(fresh=True) if r.path == path), None)
        if listed is None:
            cfg["folders"].append(os.path.realpath(folder))
        self._save_config()
        return next(r for r in self.runtimes(fresh=True) if r.path == path)

    def remove(self, rid: str) -> None:
        """Off the list -- its files stay. The default can't go (choose another first)."""
        r = self.get(rid)
        if r is None:
            raise KeyError(rid)
        if rid == self.default_id():
            raise ValueError("this is the default version -- make another one the default first")
        cfg = self.config()
        if r.source == "build":
            cfg["folders"] = [f for f in cfg["folders"] if os.path.realpath(f) != r.folder]
        elif r.path not in cfg["hidden"]:
            cfg["hidden"].append(r.path)       # the setting's or a release in runtimes/: listed no more
        cfg["pins"] = {m: v for m, v in cfg["pins"].items() if v != rid}
        self._save_config()

    def set_default(self, rid: Optional[str]) -> None:
        if rid is not None and self.get(rid) is None:
            raise KeyError(rid)
        self.config()["default"] = rid
        self._save_config()

    def set_pin(self, model_name: str, rid: Optional[str]) -> None:
        if rid is not None and self.get(rid) is None:
            raise KeyError(rid)
        pins = self.config()["pins"]
        if rid is None:
            pins.pop(model_name, None)
        else:
            pins[model_name] = rid
        self._save_config()

    # ---------------------------------------------------------------- which version a load uses

    @staticmethod
    def key_for(model_path: str) -> str:
        try:
            size = os.path.getsize(model_path)
        except OSError:
            size = 0
        return L.model_key(model_path, size)

    def pick(self, model_path: str) -> Optional[Pick]:
        rts = self.runtimes()
        c = L.choose(self.key_for(model_path), os.path.basename(model_path), rts, self.default_id() or "",
                     self.config()["pins"], self.book())
        return Pick(next(r for r in rts if r.id == c.runtime), c) if c else None

    async def pick_async(self, model_path: str) -> Optional[Pick]:
        """As `pick`, with every version's build known (the newest one matters once the default can't run it)."""
        if any((e or {}).get("load") == "unsupported" for e in self.book().entries(self.key_for(model_path)).values()):
            await self.refresh()
        return self.pick(model_path)

    async def fallback_for(self, model_path: str, failed: str) -> Optional[Pick]:
        rts = await self.refresh()
        c = L.fallback(self.key_for(model_path), os.path.basename(model_path), failed, rts, self.default_id() or "",
                       self.config()["pins"], self.book())
        return Pick(next(r for r in rts if r.id == c.runtime), c) if c else None

    def record_load(self, model_path: str, rid: str, outcome: str, error: Optional[str] = None) -> None:
        try:
            self.book().record_load(self.key_for(model_path), rid, outcome, error, time.time())
            self.save_book()
        except Exception as e:          # the book must never make a load fail
            logger.warning(f"compatibility book: {e}")

    def tokenize_bin(self, model_path: str) -> str:
        """llama-tokenize of the version this model would load with (a new tokenizer needs a new version), else the
        configured one."""
        try:
            p = self.pick(model_path)
        except Exception:
            p = None
        if p is not None:
            sibling = os.path.join(os.path.dirname(p.runtime.path), "llama-tokenize")
            if os.path.isfile(sibling) and os.access(sibling, os.X_OK):
                return sibling
        return LLAMA_TOKENIZE_BIN

    def runtime_of_command(self, cmd: List[str]) -> Optional[L.Runtime]:
        return L.runtime_for_binary(cmd[0] if cmd else "", self.runtimes())

    # ---------------------------------------------------------------- speeds from real runs

    def card_label(self, info: Dict[str, Any]) -> str:
        ids = info.get("gpu_ids") or ([info.get("gpu_id")] if info.get("gpu_id") is not None else [])
        if not ids:
            return "this machine"
        return " + ".join(_short_gpu(self.gpu_names.get(i, f"GPU {i}")) for i in ids)

    def harvest(self, port: int, info: Dict[str, Any]) -> int:
        """Read the timings of new runs from the instance's log (logs/llama-server-<port>.log) into the book; how
        many runs counted. Called when an instance stops and when the dashboard asks."""
        rid, model = info.get("runtime"), info.get("model")
        proc = info.get("process")
        pid = getattr(proc, "pid", None) or 0
        if not rid or not model:
            return 0
        path = os.path.join(LOGS_DIR, f"llama-server-{port}.log")
        start = self._log_offsets.get((port, pid), 0)
        try:
            size = os.path.getsize(path)
            if size < start:                 # a new log for a new process on this port
                start = 0
            start = max(start, size - LOG_READ_MAX)
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(size - start)
        except OSError:
            return 0
        cut = data.rfind(b"\n") + 1          # a run still being written is read next time
        self._log_offsets[(port, pid)] = start + cut
        n = 0
        key, card, now = self.key_for(model), self.card_label(info), time.time()
        for run in L.parse_timings(data[:cut].decode("utf-8", "replace")):
            prompt, gen = L.useful_speeds(run)
            if prompt is not None or gen is not None:
                self.book().record_speed(key, rid, card, prompt, gen, now)
                n += 1
        if n:
            self.save_book()
        return n

    def harvest_all(self) -> None:
        from backend.state import state
        for port, info in list(state.managed_processes.items()):
            if isinstance(port, int) and not info.get("loading"):
                self.harvest(port, info)

    # ---------------------------------------------------------------- the newest release (a hint only)

    def release_hint(self) -> Dict[str, Any]:
        """The newest release as last checked; a new check starts in the background when it is old."""
        r = self.release
        age = time.time() - (r.get("checked_at") or 0)
        stale = age > (RELEASE_RETRY_S if r.get("error") else RELEASE_TTL_S)
        if stale and (self._release_task is None or self._release_task.done()):
            try:
                self._release_task = asyncio.get_running_loop().create_task(self._check_release())
            except RuntimeError:
                pass
        newest = max((x.build for x in self.runtimes() if x.build), default=None)
        return {**r, "newest_installed": newest,
                "newer": bool(r.get("build") and newest and r["build"] > newest) or bool(r.get("build") and not newest)}

    async def _check_release(self) -> None:
        try:
            rel = await asyncio.to_thread(self.release_fetcher)
            tag = str(rel.get("tag_name") or "")
            build = int(tag.lstrip("b")) if tag.lstrip("b").isdigit() else None
            self.release = {"tag": tag or None, "build": build, "checked_at": time.time(), "error": None,
                            "url": f"https://github.com/ggml-org/llama.cpp/releases/tag/{tag}" if tag else None}
        except Exception as e:
            self.release = {**self.release, "checked_at": time.time(), "error": str(e)[:200]}

    # ---------------------------------------------------------------- installing the newest release (a click)

    def start_install(self) -> Dict[str, Any]:
        if self.install_job and self.install_job["state"] == "running":
            raise RuntimeError("an install is running already")
        job = {"state": "running", "started": time.time(), "label": "", "done": 0, "total": 0, "log": [],
               "error": None, "path": None}
        self.install_job = job
        asyncio.get_running_loop().create_task(asyncio.to_thread(self._install, job))
        return job

    def _install(self, job: Dict[str, Any]) -> None:
        class Report:
            def log(_self, msg: str) -> None:
                job["log"] = (job["log"] + [str(msg).strip()])[-12:]

            def progress(_self, label: str, done: int, total: int) -> None:
                job.update(label=label, done=done, total=total)
        try:
            from installer import llamacpp as installer
            path = installer.install(Path(self.runtimes_dir), None, Report())
            job.update(state="done", path=str(path))
        except SystemExit as e:
            job.update(state="failed", error=str(e))
        except Exception as e:
            job.update(state="failed", error=f"{type(e).__name__}: {e}")
        finally:
            self._found_at = 0.0

    # ---------------------------------------------------------------- probing a model on a version (a click)

    def start_probe(self, model_path: str, rid: str) -> Dict[str, Any]:
        if self.probe_job and self.probe_job["state"] not in ("done", "failed"):
            raise RuntimeError(f"a probe of {self.probe_job['model']} is running")
        runtime = self.get(rid)
        if runtime is None:
            raise KeyError(rid)
        job = {"model": os.path.basename(model_path), "runtime": rid, "state": "loading", "started": time.time(),
               "result": None, "error": None}
        self.probe_job = job
        asyncio.get_running_loop().create_task(self._probe(job, model_path, runtime))
        return job

    async def _probe(self, job: Dict[str, Any], model_path: str, runtime: L.Runtime) -> None:
        try:
            result = await probe(model_path, runtime, job)
        except Exception as e:      # never leaves the job hanging
            logger.exception("probe failed")
            result = {"loaded": False, "failure": "other", "error": f"{type(e).__name__}: {e}"}
        job["result"] = result
        job["state"] = "done" if result.get("loaded") else "failed"
        job["error"] = result.get("error")
        if result.get("failure") != "no-room":       # no room right now says nothing about the version
            self.book().record_probe(self.key_for(model_path), runtime.id, result, time.time())
            self.save_book()

    # ---------------------------------------------------------------- the dashboard's table

    def table(self, models: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        pins = self.config()["pins"]
        rows = []
        for m in models:
            key = self.key_for(m["path"])
            p = self.pick(m["path"])
            rows.append({"name": m["name"], "path": m["path"], "key": key, "pin": pins.get(m["name"]),
                         "choice": {"runtime": p.choice.runtime, "reason": p.choice.reason, "note": p.choice.note}
                         if p else None,
                         "cells": self.book().summary(key)})
        return rows


RUNTIMES = RuntimeService(CONFIG_FILE, BOOK_FILE, LLAMA_SERVER_BIN, RUNTIMES_DIR)


# ---------------------------------------------------------------------- the probe itself

QUESTION = "What is the capital of Bulgaria? Answer in one short sentence."
EXPECTED = "sofia"
PROSE = "Write about 100 words of calm prose about a small harbour town waking up in the morning."
PICTURE_QUESTION = "What colour fills this whole picture? Answer with one word."
PICTURE_EXPECTED = "red"
PROBE_CTX = 8192


def red_png(size: int = 64) -> bytes:
    """A plain red square as PNG (stdlib only) -- the picture question's picture."""
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


async def _ask(port: int, messages: List[Dict[str, Any]], max_tokens: int, temperature: float) -> Dict[str, Any]:
    from backend import httpclient
    async with httpclient.AsyncClient(timeout=180.0) as c:
        r = await c.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
            "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": 1, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        body = r.json()
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    t = body.get("timings") or {}
    return {"text": (msg.get("content") or msg.get("reasoning_content") or "").strip(),
            "prompt_tps": t.get("prompt_per_second"), "gen_tps": t.get("predicted_per_second"),
            "gen_n": t.get("predicted_n")}


async def probe(model_path: str, runtime: L.Runtime, job: Dict[str, Any]) -> Dict[str, Any]:
    """Load the model with this version through the GPU manager like any load, ask the capital of Bulgaria (pass =
    "Sofia"), ~100 words of prose (generation speed), a picture question when it has a vision module, unload."""
    from fastapi import HTTPException

    from backend import model_manager as mm
    traits = mm.get_model_traits(model_path) or {}
    kind = traits.get("kind") or "chat"
    started = time.monotonic()
    try:
        port = await mm.load_for_probe(model_path, runtime, kind, PROBE_CTX)
    except mm.LoadCrash as e:
        return {"loaded": False, "failure": e.failure.kind, "error": e.failure.line or str(e.detail)[:300],
                "kind": kind}
    except HTTPException as e:
        no_room = e.status_code in (409, 507)
        return {"loaded": False, "failure": "no-room" if no_room else "other", "error": str(e.detail)[:300],
                "kind": kind}
    from backend.state import state
    info = state.managed_processes.get(port) or {}
    out: Dict[str, Any] = {"loaded": True, "kind": kind, "load_s": round(time.monotonic() - started, 1),
                           "card": RUNTIMES.card_label(info)}
    try:
        if kind in ("embedding", "rerank", "decision"):
            out["note"] = "loads; no chat questions for this kind of model"
            return out
        job["state"] = "asking"
        a = await _ask(port, [{"role": "user", "content": QUESTION}], 600, 0.0)
        out.update(answer=a["text"][:300], passed=EXPECTED in a["text"].lower())
        b = await _ask(port, [{"role": "user", "content": PROSE}], 400, 0.7)
        out.update(prose_tokens=b["gen_n"], gen_tps=b["gen_tps"], prompt_tps=b["prompt_tps"])
        if info.get("mmproj_path") or mm.get_bundled_flags(model_path)[1]:
            image = "data:image/png;base64," + base64.b64encode(red_png()).decode()
            c = await _ask(port, [{"role": "user", "content": [
                {"type": "text", "text": PICTURE_QUESTION}, {"type": "image_url", "image_url": {"url": image}}]}],
                100, 0.0)
            out.update(vision_answer=c["text"][:200], vision=PICTURE_EXPECTED in c["text"].lower())
        return out
    except Exception as e:
        out.update(passed=False, error=f"{type(e).__name__}: {e}"[:300])
        return out
    finally:
        job["state"] = "unloading"
        try:
            RUNTIMES.harvest(port, info)
        except Exception:
            pass
        await mm.stop_server_by_port(port)
