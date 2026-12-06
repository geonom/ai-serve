"""llama.cpp for this machine: the newest release with prebuilt binaries, the build that fits (CUDA up to what the
driver supports, Metal on Apple Silicon, ROCm, Vulkan, else CPU) -- the same choice ai-serve makes for enrolled devices
(backend/cluster/runtimes.py), the same safe extraction as the device agent (node_agent: safe_extract)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from installer.download import fetch, get_json

GITHUB_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases"


def _release():
    for rel in get_json(f"{GITHUB_RELEASES}?per_page=10"):
        if any(a.get("name", "").startswith("llama-b") and "-bin-" in a.get("name", "") for a in rel.get("assets") or []):
            return rel
    raise SystemExit("no llama.cpp release with prebuilt binaries found")


def install(runtimes_dir: Path, variant: Optional[str] = None, report=None) -> Path:
    """Download + extract the fitting build into runtimes/<tag>-<variant>/; returns the llama-server path."""
    say = report.log if report is not None else print
    from backend.cluster.runtimes import NodeFacts, choose_runtime, parse_release
    from node_agent.llama_serve_node import detect_facts, safe_extract
    f = detect_facts()
    facts = NodeFacts(platform=f["platform"], machine=f["machine"], gpu_vendors=f["gpu_vendors"],
                      cuda_driver=tuple(f["cuda_driver"]) if f.get("cuda_driver") else None,
                      rocm=f["rocm"], vulkan=f["vulkan"])
    spec = choose_runtime(parse_release(_release()), facts, variant)
    final = runtimes_dir / f"{spec.tag}-{spec.variant}"
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    existing = list(final.rglob(exe)) if final.is_dir() else []
    if existing:
        say(f"  llama.cpp {spec.tag} ({spec.variant}): already there")
        return existing[0]
    work = runtimes_dir / f".{spec.tag}-{spec.variant}.part"
    work.mkdir(parents=True, exist_ok=True)
    for a in spec.files:
        archive = work / a.name
        fetch(a.url, archive, a.sha256, a.name, report)
        safe_extract(str(archive), str(work / "files"))
        archive.unlink()
    servers = list((work / "files").rglob(exe))
    if not servers:
        raise SystemExit("no llama-server in the downloaded archive")
    work.rename(final)
    binary = final / servers[0].relative_to(work)
    os.chmod(binary, 0o755)
    say(f"  llama.cpp {spec.tag} ({spec.variant}) in {final}")
    return binary


STALE_BUILDS = 300      # this many builds behind the newest release (a few weeks) is worth a word


def build_number(version_text: str) -> Optional[int]:
    """The build from `llama-server --version`: "version: 9670 (abc)" or "... (build 13004, commit ...)"."""
    m = re.search(r"\(build\s+(\d+)", version_text) or re.search(r"version:\s*(\d+)\b", version_text)
    return int(m.group(1)) if m else None


def stale_note(path: str, build: Optional[int], newest: Optional[int]) -> Optional[str]:
    """A line for the setup when the llama-server it will use is far behind the newest release, else None."""
    if build is None or newest is None or newest - build <= STALE_BUILDS:
        return None
    return (f"the llama-server ai-serve will use ({path}) is build {build}, the newest release is {newest}: older "
            f"builds may not load newer models (Gemma 4, Qwen4 ...). Run the setup without --skip-llamacpp, or set "
            f"LLAMA_SERVER_BIN in ai-serve.local.env to a newer one.")


def check_existing(runtimes_dir: Path, report=None) -> None:
    """With --skip-llamacpp: say which llama-server will be used, and whether it is far behind (Mac 2026-12-06: a
    fresh copy took Homebrew's build 9670 from PATH). Without network only the first part."""
    say = report.log if report is not None else print
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    own = sorted(runtimes_dir.glob(f"*/{exe}")) + sorted(runtimes_dir.glob(f"*/*/{exe}"))
    path = os.environ.get("LLAMA_SERVER_BIN") or (str(own[-1]) if own else shutil.which(exe))
    if not path:
        say("  no llama-server found: language models won't load until one is set up (setup without --skip-llamacpp)")
        return
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
        build = build_number(out.stdout + out.stderr)
    except (OSError, subprocess.SubprocessError):
        build = None
    say(f"  using llama-server {path}" + (f" (build {build})" if build else ""))
    try:
        newest = int(str(_release().get("tag_name", "")).lstrip("b"))
    except (Exception, SystemExit):     # offline or GitHub refusing: nothing to compare with
        return
    note = stale_note(path, build, newest)
    if note:
        say("  !! " + note)
