"""The setup's steps, one path for the terminal (`./ai-serve setup`) and the setup page (installer/wizard.py): ai-serve's
own Python environment, llama.cpp for this machine, each chosen offer (model downloads, plugin setup), the settings
file. Progress and output go to a `Report`; the terminal's prints them, the page's keeps them for the browser."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import threading
import sys
from pathlib import Path
from typing import Callable, List, Optional

from installer import offers as O
from installer import plugins as P

HERE = Path(__file__).resolve().parent.parent
ENV_FILE = HERE / "ai-serve.local.env"


class Report:
    """Prints to the terminal. The setup page subclasses it."""

    def step(self, label: str) -> None:
        print(f"\n== {label}", flush=True)

    def log(self, text: str) -> None:
        print(text, flush=True)

    def progress(self, label: str, done: int, total: int, estimated: bool = False) -> None:
        """`estimated`: bytes that landed in the folders a plugin's setup writes to, against the offer's size -- a
        plugin's own downloads report nothing we could read (faster_whisper hides its bar)."""
        if total:
            about = "about " if estimated else ""
            print(f"\r  {label}: {about}{done >> 20} / {total >> 20} MB ({done * 100 // total} %)", end="", flush=True)
            if done >= total and not estimated:
                print()

    def fail(self, label: str, msg: str) -> None:
        """An offer that didn't install (the others go on)."""
        self.log(f"!! {label}: {msg}")


def venv_python() -> Path:
    return HERE / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def find_uv() -> Optional[str]:
    """uv named by AI_SERVE_UV, the one a package put into bin/, or the one on the PATH."""
    for v in (os.environ.get("AI_SERVE_UV"), str(HERE / "bin" / ("uv.exe" if sys.platform == "win32" else "uv"))):
        if v and os.path.isfile(v):
            return v
    return shutil.which("uv")


def run(cmd: List[str], cwd: Path, report: Report, env: Optional[dict] = None,
        watch: Optional[Callable[[], None]] = None, every: float = 3.0) -> None:
    """A command with its output passed on line by line; CalledProcessError when it fails. `watch` is called every
    `every` seconds while it runs, and once at its end (an estimated progress bar, estimate())."""
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         text=True, errors="replace", bufsize=1, env=env)
    stop = threading.Event()
    if watch is not None:
        def loop():
            while not stop.wait(every):
                watch()
        threading.Thread(target=loop, daemon=True).start()
    try:
        for line in p.stdout:
            report.log(line.rstrip("\n"))
        code = p.wait()
    finally:
        stop.set()
    if watch is not None:
        watch()
    if code != 0:
        raise subprocess.CalledProcessError(code, cmd)


def _size(path: Path) -> int:
    """Bytes of the regular files below `path` (links not followed, so a cache's link to its blob counts once)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


class Growth:
    """How many bytes landed in some folders since it was made (a folder made later counts from nothing)."""

    def __init__(self, dirs: List[Path]):
        self.dirs = [Path(d) for d in dirs]
        self.base = sum(_size(d) for d in self.dirs)

    def grown(self) -> int:
        return max(0, sum(_size(d) for d in self.dirs) - self.base)


def estimate(dirs: List[Path], progress: Callable[..., None], label: str, total: int) -> Callable[[], None]:
    """A watch for run(): what landed in `dirs`, against what the offer said it downloads. More than announced moves
    the end along, so the bar never shows 250 of 100."""
    g = Growth(dirs)

    def watch():
        done = g.grown()
        progress(label, done, max(total, done), estimated=True)
    return watch


def download_dirs(plugin_dir: Path) -> List[Path]:
    """Where a plugin's setup puts what it downloads: its own folder, Hugging Face's cache and torch's."""
    home = Path.home()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache")
    hf = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or cache / "huggingface") / "hub")
    torch = Path(os.environ.get("TORCH_HOME") or cache / "torch")
    return [plugin_dir, hf, torch]


def core_environment(report: Report) -> None:
    """ai-serve's own Python environment (uv venv + backend/requirements.txt); quick when it is there already."""
    uv = find_uv()
    if not uv:
        raise SystemExit("uv is needed: https://docs.astral.sh/uv/ (curl -LsSf https://astral.sh/uv/install.sh | sh)")
    report.step("ai-serve's Python environment")
    if not venv_python().exists():
        run([uv, "venv", "-q", "--python", "3.12", str(HERE / "venv")], HERE, report)
    run([uv, "pip", "install", "-q", "--python", str(venv_python()), "-r", str(HERE / "backend" / "requirements.txt")],
        HERE, report)
    example = HERE / "ai-serve.example.env"
    if not ENV_FILE.exists() and example.exists():
        shutil.copyfile(example, ENV_FILE)


def _legacy_folder(offer: O.Offer) -> Optional[str]:
    """plugins/<x>-serve: where this plugin lived when the plugins came bundled (before 2026-12-03)."""
    from backend.plugins import sources
    src = sources.find(sources.load(None)[0], offer.plugin or "")
    return src.legacy_folder if src and src.legacy_folder else None


def setup_plugin(offer: O.Offer, report: Report) -> None:
    plugins = HERE / "plugins"
    d = plugins / offer.plugin
    legacy = _legacy_folder(offer)
    old = plugins / legacy if legacy else None
    if old is not None and old.is_dir():
        # from the time the plugins came bundled: used as it is -- or, when a pull of ai-serve took its code, adopted
        # in place (its venv and models stay), never a second copy next to it (step A4, 2026-12-03)
        if not (old / "llama-serve.service.json").is_file() and not (old / ".git").exists() and offer.git:
            report.log(f"plugins/{legacy}: its code moved to {offer.git} -- adopting the folder")
            P.adopt(offer.git, old, plugins)
        d = old
    elif not d.is_dir() and offer.git:   # cloned from its own repository, manifest checked like `plugin add`
        report.log(f"{offer.git} -> plugins/{offer.plugin}")
        P.add(offer.git, plugins, offer.plugin)
    if not d.is_dir():
        raise SystemExit(f"plugins/{offer.plugin} is missing -- and it has no repository to clone it from")
    script, *args = offer.setup
    report.log(f"plugins/{d.name}/{script} {' '.join(args)}")
    env = dict(os.environ)
    # a shell-wide HF_HUB_ENABLE_HF_TRANSFER=1 breaks every download in a plugin venv without hf_transfer (2026-12-03)
    env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    uv = find_uv()
    if uv:   # the plugins' setup scripts call `uv`; a bundled one is put first on their PATH
        env["PATH"] = os.path.dirname(uv) + os.pathsep + env.get("PATH", "")
    progress = getattr(report, "progress", None)
    watch = (estimate(download_dirs(d), progress, offer.label, int(offer.size_gb * 1e9))
             if offer.size_gb and progress else None)
    run(["bash", str(d / script), *args], d, report, env, watch=watch)
    P.mark_set_up(d)   # ran through: no longer "downloaded, not set up yet" (as cli.py and the dashboard do)


def install(picked: List[O.Offer], report: Report, skip_llamacpp: bool = False,
            before_each: Callable[[str], None] = lambda _id: None) -> str:
    """llama.cpp + every chosen offer + the settings file. `before_each(id)` lets the page mark the current offer.
    An offer that fails doesn't stop the others (2026-12-01: one broken download ended the whole setup); the settings
    file gets what did install. Returns what is missing and how to add it later ("" when everything installed)."""
    llama_server = None
    if not skip_llamacpp:
        report.step("llama.cpp for this machine")
        from installer import llamacpp
        binary = llamacpp.install(HERE / "runtimes", report=report)
        llama_server = "./" + binary.relative_to(HERE).as_posix()
    else:
        from installer import llamacpp
        llamacpp.check_existing(HERE / "runtimes", report)
    done: List[O.Offer] = []
    failed: List[tuple] = []
    for o in picked:
        before_each(o.id)
        report.step(o.label)
        try:
            if o.files:
                from installer import download
                for f in o.files:
                    download.hf_download(f.repo, f.path, HERE / "models" / f.save_as, report)
            if o.plugin:
                setup_plugin(o, report)
            done.append(o)
        except (Exception, SystemExit) as e:   # KeyboardInterrupt still stops everything
            msg = str(e) or type(e).__name__
            report.fail(o.label, msg)
            failed.append((o, msg))
    text = ENV_FILE.read_text(encoding="utf-8") if ENV_FILE.exists() else \
        "# this machine's settings (ai-serve.example.env lists them all)\n"
    ENV_FILE.write_text(O.merge_env(text, O.env_updates(done, llama_server)), encoding="utf-8")
    if not failed:
        return ""
    return ("Not installed:\n" + "\n".join(f"- {o.label}: {msg}" for o, msg in failed)
            + "\nThe rest is installed. To add these later: ./ai-serve setup --offers "
            + ",".join(o.id for o, _ in failed) + " --yes")
