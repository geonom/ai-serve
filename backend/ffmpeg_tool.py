"""The ffmpeg program the gateway converts with (voice clips for the voice library, reference clips for TTS).

A fresh machine often has none (a Mac without Homebrew; GitHub's Linux runner -- found by the CPU smoke test
2026-12-12, in stt-serve first). ai-serve installs no system packages, so backend/requirements.txt has imageio-ffmpeg
(a static ffmpeg for Linux x86_64/aarch64, macOS Intel/Apple Silicon and Windows; no ffprobe). At start
(backend/main.py), when no `ffmpeg` is on the PATH, that program is linked as `ffmpeg` into .ffmpeg-bin and the folder
put first on the PATH. An ffmpeg already on the PATH is used as it is. stt-serve has the same rules
(stt_serve/ffmpeg.py). Tests: tests/unit/test_ffmpeg_tool.py."""
from __future__ import annotations

import logging
import os
import shutil

logger = logging.getLogger(__name__)

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".ffmpeg-bin")
MISSING = ("no ffmpeg: uploaded voice clips can't be converted -- install the gateway's requirements again "
           "(they include imageio-ffmpeg) or install ffmpeg")


def _bundled() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ensure(env=None, folder: str = FOLDER, which=shutil.which, bundled=_bundled):
    """The ffmpeg this process and its children use, or None (then MISSING is logged)."""
    env = os.environ if env is None else env
    found = which("ffmpeg", path=env.get("PATH", ""))
    if found and os.path.dirname(found) != folder:
        return found
    try:
        exe = bundled()
    except Exception as e:  # noqa: BLE001 -- the package missing or no binary for this platform
        logger.warning("%s (%s)", MISSING, e)
        return None
    os.makedirs(folder, exist_ok=True)
    link = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if os.path.realpath(link) != os.path.realpath(exe):
        if os.path.lexists(link):
            os.remove(link)              # our own link to an older bundled program
        if os.name == "nt":
            shutil.copy2(exe, link)
        else:
            os.symlink(exe, link)
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != folder]
    env["PATH"] = os.pathsep.join([folder] + parts)
    return link
