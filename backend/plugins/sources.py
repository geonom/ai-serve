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
from dataclasses import asdict, dataclass, field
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
    # what it does on this kind of machine ("apple", "nvidia", "cpu"), from what was measured (owner's Mac test
    # 2026-12-08: nothing said what runs on a Mac), and a word on its models' licences
    here: Dict[str, str] = field(default_factory=dict, hash=False, compare=False)
    model_licenses: str = ""


def _gh(name: str) -> str:
    return f"https://github.com/geonom/{name}"


# The official plugins, each in its own public repository since 2026-12-03 (TODO.md, step A2). An entry whose repository
# doesn't exist yet would say published=False: listed, not installable.
OFFICIAL: Tuple[PluginSource, ...] = (
    PluginSource("ai-serve-tts", "Speech (TTS)", _gh("ai-serve-tts"), ("tts",),
                 "Reads text aloud in natural voices, also in a voice you record yourself (voice cloning).",
                 6.5, "AGPL-3.0", manifest_id="tts-serve", official=True, legacy_folder="tts-serve",
                 here={"apple": "On this Mac: Chatterbox through MLX, a sentence in a few seconds; the other voices are "
                                "made for NVIDIA cards.",
                       "nvidia": "With this NVIDIA card: every voice engine, a sentence in about a second.",
                       "cpu": "Without a graphics card: very slow -- Piper (below) is the better choice."},
                 model_licenses="Each voice engine has its own licence (OmniVoice: non-commercial)."),
    PluginSource("ai-serve-stt", "Transcription (STT)", _gh("ai-serve-stt"), ("stt",),
                 "Turns recordings into text, tells speakers apart, makes subtitles.",
                 8.0, "AGPL-3.0", manifest_id="stt-serve", official=True, legacy_folder="stt-serve",
                 setup_args=("--download",),
                 here={"apple": "On this Mac: Whisper through MLX on the Mac's GPU (new, not yet tried on a Mac).",
                       "nvidia": "With this NVIDIA card: WhisperX, faster than real time.",
                       "cpu": "Without a graphics card: Whisper medium on the processor, slower than real time."}),
    PluginSource("ai-serve-image", "Images, video, music (ComfyUI)", _gh("ai-serve-image"), ("image", "video", "audio"),
                 "Makes pictures from descriptions, edits photos, cuts out backgrounds, turns pictures into short "
                 "videos, and makes music and sound effects. Its models are chosen after setting it up.",
                 6.0, "AGPL-3.0", manifest_id="comfyui", official=True, legacy_folder="image-serve",
                 setup_args=(),   # no model unasked (owner 2026-12-08): they're picked from its download list
                 here={"apple": "On this Mac: pictures (~1 min), editing with FLUX.2 klein, sound effects; video slow "
                                "(LTX: 4 s at 512x512 in ~4 min); Qwen-Image-Edit doesn't run here.",
                       "nvidia": "With this NVIDIA card: pictures in seconds, editing, video (16 GB or more), music and "
                                 "sound effects.",
                       "cpu": "Without a graphics card: pictures very slowly, no video."},
                 model_licenses="Its models have their own licences, shown before each download -- e.g. LTX-2: free "
                                "below USD 10 million annual revenue; Wan 2.2: Apache-2.0."),
    PluginSource("ai-serve-sd", "Images (Iris)", _gh("ai-serve-sd"), ("image",),
                 "Makes pictures from descriptions -- small and quick to set up.",
                 5.5, "AGPL-3.0", manifest_id="sd-serve", official=True, legacy_folder="sd-serve",
                 setup_args=("--models",),
                 here={"apple": "On this Mac: a picture in well under a minute.",
                       "nvidia": "With this NVIDIA card: a picture in seconds.",
                       "cpu": "Without a graphics card: works, a picture takes minutes."},
                 model_licenses="Iris-3B Turbo: Apache-2.0."),
    PluginSource("ai-serve-vision", "Image analysis", _gh("ai-serve-vision"), ("vision",),
                 "Finds faces in photos and tells them apart, finds objects.",
                 0.5, "AGPL-3.0", manifest_id="vision-serve", official=True, legacy_folder="vision-serve",
                 here={"apple": "On this Mac: yes, on the processor.", "nvidia": "With this NVIDIA card: yes.",
                       "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-piper", "Speech (Piper)", _gh("ai-serve-piper"), ("tts",),
                 "Reads text aloud quickly in fixed voices -- runs on any processor, even a Raspberry Pi.",
                 0.3, "MIT", manifest_id="piper", official=True,
                 setup_args=("--voices", "de_DE-thorsten-medium,en_US-ljspeech-medium"),
                 here={"apple": "On this Mac: yes, quickly.", "nvidia": "Here: yes, quickly (no graphics card needed).",
                       "cpu": "Without a graphics card: yes, quickly."},
                 model_licenses="Each voice says its licence (some are non-commercial)."),
    PluginSource("ai-serve-assistant", "Assistant", _gh("ai-serve-assistant"), ("assistant",),
                 "A personal assistant: projects with your files, conversations, and jobs it works through step by "
                 "step with ai-serve's models and the tools you switch on (search, code, mail). Also for other apps "
                 "through /v1/assistant/jobs. For you alone.",
                 0.3, "AGPL-3.0", manifest_id="assistant", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (no graphics card of its own; it uses ai-serve's models).",
                       "cpu": "Without a graphics card: yes, as fast as the language model here."}),
    PluginSource("ai-serve-web", "Web", _gh("ai-serve-web"), ("tools",),
                 "Lets the assistant and other agents search the web, read public pages and download pictures and "
                 "PDFs -- Wikipedia search without any setup, the whole web with the SearXNG plugin; never this "
                 "computer or your home network. Each call asks you first until you let it run on its own.",
                 0.1, "AGPL-3.0", manifest_id="web", official=True,
                 here={"apple": "On this Mac: yes.", "nvidia": "Here: yes (no graphics card needed).",
                       "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-searxng", "SearXNG", _gh("ai-serve-searxng"), ("tools",),
                 "A search engine of your own for the web plugin, so it searches the whole web instead of "
                 "only Wikipedia. Runs on this computer only; no account, no key, no Docker. Your searches go to the "
                 "search engines it asks.",
                 0.2, "AGPL-3.0", manifest_id="searxng", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (no graphics card needed).", "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-code", "Code sandbox", _gh("ai-serve-code"), ("tools",),
                 "Lets the assistant and other agents run Python code and its tests in a sandbox -- no network, no "
                 "access to your files, time and memory limits. Each run asks you first until you let it run on its "
                 "own.",
                 0.1, "AGPL-3.0", platforms=("linux", "darwin"), manifest_id="code", official=True,
                 here={"apple": "On this Mac: yes, in macOS's own sandbox (sandbox-exec; its tests pass on GitHub's "
                                "Mac, not yet tried on another).",
                       "nvidia": "Here: yes (needs bubblewrap).",
                       "cpu": "Here: yes (needs bubblewrap)."}),
    PluginSource("ai-serve-mail", "Mail", _gh("ai-serve-mail"), ("tools",),
                 "Lets the assistant and other agents read, sort and write your mail (one account, IMAP/SMTP). Every "
                 "mail it sends waits for your yes.",
                 0.1, "AGPL-3.0", manifest_id="mail", official=True,
                 here={"apple": "On this Mac: yes.", "nvidia": "Here: yes (no graphics card needed).",
                       "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-folders", "Folders", _gh("ai-serve-folders"), ("tools",),
                 "Lets the assistant and other agents look into folders you open: list, find and read files, hand on "
                 "pictures and PDFs. Read only; never system folders, your whole home folder or hidden files.",
                 0.1, "AGPL-3.0", manifest_id="folders", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (no graphics card needed).", "cpu": "Without a graphics card: yes."}),
    # owner 2026-12-11: a second brain (after github.com/coleam00/claude-code-second-brain, MIT) for the assistant and
    # other agents -- Markdown in a Nextcloud folder; the plugin keeps the "state or event" rules itself
    PluginSource("ai-serve-brain", "Second brain", _gh("ai-serve-brain"), ("tools",),
                 "Notes the assistant and other agents read and keep up to date, in a folder of your Nextcloud or on "
                 "this computer: what is true now, a log per day, a page per person and project. Agents never delete "
                 "or rewrite a page.",
                 0.1, "AGPL-3.0", manifest_id="brain", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (no graphics card needed).", "cpu": "Without a graphics card: yes."}),
    # owner 2026-12-12: a CPU way to read scans and photos of pages, for machines without a GPU (RapidOCR, Apache-2.0)
    PluginSource("ai-serve-ocr", "Text recognition (OCR)", _gh("ai-serve-ocr"), ("ocr",),
                 "Reads the text in scans and photos of pages on the processor, about half a second per page -- no "
                 "graphics card needed. ai-serve uses it for plain text when there is no graphics card.",
                 0.4, "AGPL-3.0", manifest_id="ocr", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (on the processor).", "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-maps", "Maps", _gh("ai-serve-maps"), ("tools",),
                 "Lets the assistant and other agents find places, measure distances, plan routes by car, bike or on "
                 "foot and draw map pictures, from OpenStreetMap. Each call asks you first until you let it run on its "
                 "own.",
                 0.1, "AGPL-3.0", manifest_id="maps", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (no graphics card needed).", "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-nextcloud", "Nextcloud", _gh("ai-serve-nextcloud"), ("tools",),
                 "Lets the assistant and other agents read your Nextcloud calendar and notes and create and change "
                 "entries, with an app password you enter in its settings. Deleting is off unless you switch it on.",
                 0.1, "AGPL-3.0", manifest_id="nextcloud", official=True,
                 here={"apple": "On this Mac: yes (not tried on a Mac yet).",
                       "nvidia": "Here: yes (no graphics card needed).", "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-libreoffice", "LibreOffice", _gh("ai-serve-libreoffice"), ("tools",),
                 "Lets the assistant and other agents write and edit documents, spreadsheets and slides with "
                 "LibreOffice, only in a working folder you choose. Brings its own LibreOffice (about 220 MB).",
                 0.1, "AGPL-3.0", platforms=("linux",), manifest_id="libreoffice", official=True,
                 here={"apple": "Not on a Mac yet.", "nvidia": "Here: yes (no graphics card needed).",
                       "cpu": "Without a graphics card: yes."}),
    PluginSource("ai-serve-strata", "Strata", _gh("ai-serve-strata"), ("llm",),
                 "A very large language model spread over all graphics cards of this computer.",
                 None, "AGPL-3.0", platforms=("linux",), manifest_id="strata", official=True,
                 here={"apple": "Not on a Mac.", "nvidia": "With NVIDIA cards and a lot of RAM; takes every card while "
                                                           "it runs.",
                       "cpu": "Needs NVIDIA cards."}),
    # owner 2026-12-11: for the Mac crowd -- Qwen4-35B-A3B through mote (Zig + Metal, github.com/ddalcu/mote, MIT);
    # its setup picks the pack by mote's own rule (24 GB Mac: UD-IQ1_M, 16 GB: UD-IQ1_S)
    PluginSource("ai-serve-mote", "Qwen4 on the Mac (mote)", _gh("ai-serve-mote"), ("llm",),
                 "Qwen4-35B-A3B, a large language model that also reads images, on a Mac's graphics chip through mote, "
                 "a small engine made for this one model. Experimental.",
                 23.3, "AGPL-3.0", platforms=("darwin",), manifest_id="mote", official=True,
                 here={"apple": "On this Mac: yes, with macOS 26 or later (not tried on a Mac by us yet).",
                       "nvidia": "Only on a Mac with Apple Silicon.", "cpu": "Only on a Mac with Apple Silicon."},
                 model_licenses="Qwen4: Apache-2.0; mote: MIT."),
    # owner 2026-12-13: language models on a Mac through Splash (github.com/incoai/splash, Apple Silicon M3+, macOS
    # 26.4+, Apache-2.0); its setup lists the models Splash itself suggests for the Mac's memory and downloads none
    PluginSource("ai-serve-splash", "Language models on the Mac (Splash)", _gh("ai-serve-splash"), ("llm",),
                 "Language models such as Qwen4-35B-A3B on a Mac's graphics chip through Splash, an engine made for "
                 "Apple Silicon. One model at a time, started when asked for. Experimental.",
                 0.1, "AGPL-3.0", platforms=("darwin",), manifest_id="splash", official=True,
                 here={"apple": "On this Mac: with an M3 or newer and macOS 26.4 or later (tried on an M5 Pro with 24 "
                                "GB). A model downloads on its first use, 14 to 37 GB.",
                       "nvidia": "Only on a Mac with Apple Silicon.", "cpu": "Only on a Mac with Apple Silicon."},
                 model_licenses="Splash: Apache-2.0; Qwen models: Apache-2.0."),
    # an app, not a capability (owner 2026-12-08): its results pages; it measures the models through /v1
    PluginSource("ai-serve-benchmark", "Benchmark", _gh("ai-serve-benchmark"), (),
                 "Tests which of your language models can do which everyday task, how reliably and how fast. Early "
                 "alpha.",
                 0.4, "AGPL-3.0", manifest_id="benchmark", official=True,
                 here={"apple": "On this Mac: yes (a quick test of one model takes about an hour).",
                       "nvidia": "Here: yes (a quick test of one model takes about an hour).",
                       "cpu": "Without a graphics card: yes, but slowly."}),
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


def machine_kind(platform: str, machine: str, nvidia: bool) -> str:
    """The kind of machine for PluginSource.here: an Apple Silicon Mac, one with an NVIDIA card, or the processor."""
    if platform == "darwin" and machine in ("arm64", "aarch64"):
        return "apple"
    return "nvidia" if nvidia else "cpu"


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
            not_set_up: Iterable[str] = (), machine: str = "") -> List[Dict[str, Any]]:
    """`machine` (machine_kind()): `here` becomes what the plugin does on this kind of machine, one sentence."""
    inst, waiting = set(installed), set(not_set_up)
    rows = []
    for s in sources:
        row = {k: v for k, v in asdict(s).items()}
        row["here"] = s.here.get(machine, "")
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
