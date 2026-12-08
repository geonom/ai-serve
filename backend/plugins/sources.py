"""The plugins ai-serve knows how to install -- pure rules; tests tests/unit/test_plugin_sources.py.

Owner 2026-12-03: every plugin gets a repository of its own (`ai-serve-<kind>`) and is installed by a click (the
dashboard, `./ai-serve setup`, the Playground's suggestions -- the Playground only at home). Plugins can still come
any time: a git URL the owner gives (dashboard or `./ai-serve plugin add`), and any folder with a valid manifest is
discovered (backend/services). This list only says what a click may install.

Threat model: an entry is acted on -- cloned, and (after the owner's yes) its setup.sh run. So:
- repo: only what `plugin add` accepts (installer/plugins.check_url: https or ssh, no options, no local paths);
  id: a plain folder name; manifest_id: the id its app's manifest will have (how "installed" is told);
- official entries ship with ai-serve; the owner's own come from plugin_sources.json (PLUGIN_SOURCES_FILE) and can
  never replace an official one (same id or same repository); a broken own entry is an error for that entry only;
- an official plugin whose repository isn't published yet is listed but can't be installed (state `unpublished`)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.plugins.contracts import CAPABILITIES
from installer.plugins import PluginError, check_url

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
PLATFORMS = ("linux", "darwin", "android", "win32")
FIELDS = {"id", "name", "repo", "capabilities", "description", "size_gb", "license", "platforms", "manifest_id",
          "setup_args"}
_ARG = re.compile(r"^[A-Za-z0-9._,=:+/-]{1,200}$")


@dataclass(frozen=True)
class PluginSource:
    id: str                          # also the folder it is cloned into
    name: str
    repo: str
    capabilities: Tuple[str, ...]
    description: str = ""
    size_gb: Optional[float] = None  # rough: what its setup downloads with its default models
    license: str = ""                # of the plugin's own code (the models it fetches say theirs)
    platforms: Tuple[str, ...] = ()  # empty = everywhere
    manifest_id: str = ""            # the id in its llama-serve.service.json
    official: bool = False
    published: bool = True
    setup_args: Tuple[str, ...] = ()  # for its setup.sh (run only after the owner's yes); its models come later
    legacy_folder: str = ""           # its folder under plugins/ when it still came bundled (before 2026-12-03)


def _gh(name: str) -> str:
    return f"https://github.com/geonom/{name}"


# The official plugins, each in its own public repository since 2026-12-03 (TODO.md, step A2). An entry whose repository
# doesn't exist yet would say published=False: listed, not installable.
OFFICIAL: Tuple[PluginSource, ...] = (
    PluginSource("ai-serve-tts", "Speech (TTS)", _gh("ai-serve-tts"), ("tts",),
                 "Text to speech with voice cloning: CosyVoice 3, Chatterbox, OmniVoice, Qwen3-TTS, VoxCPM2.",
                 6.5, "AGPL-3.0", manifest_id="tts-serve", official=True, legacy_folder="tts-serve"),
    PluginSource("ai-serve-stt", "Transcription (STT)", _gh("ai-serve-stt"), ("stt",),
                 "Speech to text: WhisperX with speakers, Nemotron, MOSS-Transcribe.",
                 8.0, "AGPL-3.0", manifest_id="stt-serve", official=True, legacy_folder="stt-serve",
                 setup_args=("--download",)),
    PluginSource("ai-serve-image", "Images, video, music (ComfyUI)", _gh("ai-serve-image"), ("image", "video", "audio"),
                 "ComfyUI for images, editing, background removal, upscaling, video, music and sound effects. "
                 "Its models are chosen after setting it up.",
                 6.0, "AGPL-3.0", manifest_id="comfyui", official=True, legacy_folder="image-serve",
                 setup_args=()),   # no model unasked (owner 2026-12-08): they're picked from its download list
    PluginSource("ai-serve-sd", "Images (Iris)", _gh("ai-serve-sd"), ("image",),
                 "Image generation with Iris (stable-diffusion.cpp), small and quick to set up.",
                 5.5, "AGPL-3.0", manifest_id="sd-serve", official=True, legacy_folder="sd-serve",
                 setup_args=("--models",)),
    PluginSource("ai-serve-vision", "Image analysis", _gh("ai-serve-vision"), ("vision",),
                 "Faces (YuNet + AuraFace) and objects in photos.",
                 0.5, "AGPL-3.0", manifest_id="vision-serve", official=True, legacy_folder="vision-serve"),
    PluginSource("ai-serve-piper", "Speech (Piper)", _gh("ai-serve-piper"), ("tts",),
                 "Piper text to speech: small, runs on any CPU, no voice cloning.",
                 0.3, "MIT", manifest_id="piper", official=True,
                 setup_args=("--voices", "de_DE-thorsten-medium,en_US-ljspeech-medium")),
    PluginSource("ai-serve-strata", "Strata", _gh("ai-serve-strata"), ("llm",),
                 "Qwen3.8-Flash-Next across all GPUs (takes every GPU while it runs).",
                 None, "AGPL-3.0", platforms=("linux",), manifest_id="strata", official=True),
    # an app, not a capability (owner 2026-12-08): its results pages; it measures the models through /v1
    PluginSource("ai-serve-benchmark", "Benchmark", _gh("ai-serve-benchmark"), (),
                 "Everyday tasks for the local models, scored exactly: which model can do what, how reliably and how "
                 "fast. Early alpha.",
                 0.4, "AGPL-3.0", manifest_id="benchmark", official=True),
)


def _entry(d: Any) -> PluginSource:
    if not isinstance(d, dict):
        raise ValueError("an entry is an object")
    unknown = sorted(set(d) - FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s) {', '.join(unknown)}")
    pid = d.get("id")
    if not isinstance(pid, str) or not _ID.match(pid):
        raise ValueError(f"id {pid!r}: a plain folder name (a-z 0-9 . _ -)")
    name = d.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
        raise ValueError(f"{pid}: name must be 1-60 characters")
    try:
        repo = check_url(d.get("repo") if isinstance(d.get("repo"), str) else "")
    except PluginError as e:
        raise ValueError(f"{pid}: repo: {e}")
    caps = d.get("capabilities")
    if not isinstance(caps, list) or not caps or not all(isinstance(c, str) and c in CAPABILITIES for c in caps):
        raise ValueError(f"{pid}: capabilities must be a non-empty list of {', '.join(CAPABILITIES)}")
    desc = d.get("description", "")
    if not isinstance(desc, str) or len(desc) > 300:
        raise ValueError(f"{pid}: description at most 300 characters")
    size = d.get("size_gb")
    if size is not None and (isinstance(size, bool) or not isinstance(size, (int, float)) or not 0 <= size <= 2000):
        raise ValueError(f"{pid}: size_gb must be a number of GB")
    lic = d.get("license", "")
    if not isinstance(lic, str) or len(lic) > 120:
        raise ValueError(f"{pid}: license at most 120 characters")
    plats = d.get("platforms", [])
    if not isinstance(plats, list) or not all(p in PLATFORMS for p in plats):
        raise ValueError(f"{pid}: platforms from {', '.join(PLATFORMS)}")
    args = d.get("setup_args", [])
    if not isinstance(args, list) or len(args) > 20 or not all(isinstance(a, str) and _ARG.match(a) for a in args):
        raise ValueError(f"{pid}: setup_args must be a list of plain words for its setup.sh")
    mid = d.get("manifest_id", pid)
    if not isinstance(mid, str) or not re.match(r"^[a-z0-9][a-z0-9-]{0,63}$", mid):
        raise ValueError(f"{pid}: manifest_id must be the app's manifest id (a-z 0-9 -)")
    return PluginSource(pid, name.strip(), repo, tuple(caps), desc, float(size) if size is not None else None, lic,
                        tuple(plats), mid, official=False, published=True, setup_args=tuple(args))


def _same_repo(a: str, b: str) -> bool:
    norm = lambda u: u.lower().rstrip("/").removesuffix(".git")  # noqa: E731
    return norm(a) == norm(b)


def load(data: Any) -> Tuple[List[PluginSource], List[str]]:
    """Official entries + the owner's (plugin_sources.json content, or None). Never raises."""
    out: List[PluginSource] = list(OFFICIAL)
    errors: List[str] = []
    if data is None:
        return out, errors
    items = data.get("plugins") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return out, ['plugin_sources.json: expected {"plugins": [...]}']
    for i, d in enumerate(items):
        try:
            s = _entry(d)
        except ValueError as e:
            errors.append(f"plugin_sources.json entry {i}: {e}")
            continue
        clash = next((o for o in out if o.id == s.id or _same_repo(o.repo, s.repo)), None)
        if clash is not None:
            errors.append(f"plugin_sources.json entry {i}: {s.id} clashes with {clash.id} ({'official' if clash.official else 'listed before'})")
            continue
        out.append(s)
    return out, errors


def state(s: PluginSource, installed: Iterable[str], platform: str, not_set_up: Iterable[str] = ()) -> str:
    """installed | not_set_up (cloned, its setup.sh hasn't run through) | missing | unsupported (not for this
    platform) | unpublished (official, no repository yet)."""
    if s.manifest_id in set(not_set_up):
        return "not_set_up"
    if s.manifest_id in set(installed):
        return "installed"
    if s.platforms and platform not in s.platforms:
        return "unsupported"
    if not s.published:
        return "unpublished"
    return "missing"


def listing(sources: Sequence[PluginSource], installed: Iterable[str], platform: str,
            not_set_up: Iterable[str] = ()) -> List[Dict[str, Any]]:
    inst, waiting = set(installed), set(not_set_up)
    rows = []
    for s in sources:
        row = {k: v for k, v in asdict(s).items()}
        row["capabilities"] = list(s.capabilities)
        row["platforms"] = list(s.platforms)
        row["setup_args"] = list(s.setup_args)
        row["state"] = state(s, inst, platform, waiting)
        rows.append(row)
    return rows


def providing(sources: Sequence[PluginSource], capability: str) -> List[PluginSource]:
    return [s for s in sources if capability in s.capabilities]


def find(sources: Sequence[PluginSource], plugin_id: str) -> Optional[PluginSource]:
    return next((s for s in sources if s.id == plugin_id), None)
