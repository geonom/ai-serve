"""What a fresh ai-serve install offers to set up -- pure rules, no I/O (tests tests/unit/test_installer_offers.py).

Owner, 2026-10-21: the installer offers a few basic services with their models, optionally: a small LLM that also reads
images (Gemma 4 E4B, or E2B when it should be particularly small), speech output (Chatterbox Multilingual -- through MLX
on Apple Silicon), transcription (Whisper via stt-serve) and text-to-image (Iris-3B Turbo via sd-serve). Each offer
says what it downloads and roughly how much, and which plugin folder / setup step it needs.

Suggestions (2026-10-26, owner: proposals that follow the hardware found): `recommend()` says yes/no with a reason for
every offer from the largest NVIDIA card's memory (or, on Apple Silicon, the part of the RAM Metal lets the GPU use),
the RAM and the free disk space; the interactive setup uses them as its defaults, `--recommended` takes them as they
are. Unknown figures (detection failed) keep the defaults from before."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HfFile:
    repo: str
    path: str
    save_as: str          # file name under the models dir


@dataclass(frozen=True)
class Offer:
    id: str
    label: str
    what: str                                  # one line for people
    size_gb: float                             # rough download + install size
    license: str
    files: Tuple[HfFile, ...] = ()             # model files the core downloads (llama.cpp models)
    plugin: Optional[str] = None               # plugins/<name> to set up
    git: Optional[str] = None                  # its repository: cloned into plugins/<plugin> first (plugin add)
    setup: Tuple[str, ...] = ()                # command inside the plugin folder
    chat_model: Optional[str] = None           # becomes DEFAULT_CHAT_MODEL


@dataclass(frozen=True)
class Machine:
    system: str          # Linux / Darwin
    machine: str         # x86_64 / arm64 / aarch64
    nvidia: bool = False
    gpus_mb: Tuple[int, ...] = ()   # memory of each NVIDIA GPU; () = none or not measured
    ram_mb: int = 0                 # 0 = unknown
    disk_free_gb: float = 0         # where ai-serve lives; 0 = unknown
    macos_major: int = 0            # 26 for macOS 26; 0 = unknown or not a Mac

    @property
    def apple_silicon(self) -> bool:
        return self.system == "Darwin" and self.machine == "arm64"

    @property
    def gpu_gb(self) -> Optional[float]:
        """Memory a model can use on one GPU: the largest NVIDIA card; on Apple Silicon Metal's share of the RAM (~2/3
        up to 36 GB, 3/4 above -- as the gateway counts it); 0 without a GPU; None when not measured."""
        if self.nvidia:
            return max(self.gpus_mb) / 1024 if self.gpus_mb else None
        if self.apple_silicon:
            if not self.ram_mb:
                return None
            ram = self.ram_mb / 1024
            return ram * (2 / 3 if ram <= 36 else 3 / 4)
        return 0.0


DISK_RESERVE_GB = 10   # left free after the downloads


def _gemma(size: str, model_gb: float, mmproj_gb: float) -> Offer:
    """unsloth's quantization-aware builds (2026-12-01; smaller than Q4_K_M at the same quality, tried on a 24 GB Mac:
    12B 7.3-8.3 GB in use, E4B 4.3-4.9 GB, 8k-32k context -- Gemma 4's sliding-window attention keeps the context
    cheap). Names as on Hugging Face (12B with a capital B)."""
    repo = f"unsloth/gemma-4-{size}-it-qat-GGUF"
    main = f"gemma-4-{size}-it-qat-UD-Q4_K_XL.gguf"
    stem = main[:-len(".gguf")]
    return Offer(
        id=f"llm-gemma-{size.lower()}", label=f"Language model Gemma 4 {size} (also reads images)",
        what=f"Chat, texts, describing images -- {size}, 4-bit; runs with llama.cpp on a GPU, a Mac or the CPU",
        size_gb=round(model_gb + mmproj_gb, 1), license="Gemma Terms of Use (commercial use allowed)",
        # the vision module is saved as <model stem>-mmproj-F16.gguf so ai-serve pairs it with the model by name
        files=(HfFile(repo, main, main), HfFile(repo, "mmproj-F16.gguf", f"{stem}-mmproj-F16.gguf")),
        chat_model=main)


def _comfyui(m: Machine) -> Offer:
    """With 8-12 GB on an NVIDIA card: Z-Image + FLUX.2 [klein] 4B only (klein shares Z-Image's text encoder; ~8.5 GB in
    use) -- Qwen-Image-Edit 2511 wants more; otherwise both editors. A Mac always gets the light set: Qwen-Image-Edit's
    text encoder is fp8, which Metal (MPS) can't run (2026-12-01)."""
    gpu = m.gpu_gb
    light = m.apple_silicon or (m.nvidia and gpu is not None and gpu < 12)
    if light:
        what, models, size = ("Z-Image Turbo, editing from up to four images (FLUX.2 [klein] 4B); "
                              "Qwen-Image-Edit 2511 and MOSS-Image as later downloads"), "z-image-turbo,flux2-klein-4b", 18.5
    else:
        what, models = ("Editing by instruction, style transfer (Qwen-Image-Edit 2511), FLUX.2 [klein] 4B, Z-Image Turbo; "
                        "MOSS-Image (text in images, positions) as a later download"), "z-image-turbo,qwen-edit-2511,flux2-klein-4b"
        size = 35.0 if m.nvidia else 32.0
    return Offer(id="image-comfyui", label="Image editing + more image models (ComfyUI)",
                 what=what,
                 size_gb=size, license="Apache-2.0 (models), GPL-3.0 (ComfyUI)",
                 plugin="ai-serve-image", git="https://github.com/geonom/ai-serve-image", setup=("setup.sh", "--models", models))


# mote's packs as its setup picks them (ai-serve-mote's rules.py = mote's own rule): the largest pack whose first shard
# + the vision tower + 1 GiB fit 80 % of Metal's working set; download = both shards + the 0.9 GB vision tower.
_MOTE_PACKS = (("UD-IQ1_S", 9.75, 22.2), ("UD-IQ1_M", 10.83, 23.3), ("UD-IQ2_XXS", 11.88, 24.3),
               ("UD-IQ2_XS", 12.95, 25.4), ("UD-IQ2_M", 15.09, 27.5), ("UD-Q3_K_XL", 19.36, 31.8),
               ("UD-Q4_K_XL", 24.72, 37.1), ("UD-Q6_K", 29.19, 51.8), ("Q8_0", 38.23, 60.9))


def _mote(m: Machine) -> Optional[Offer]:
    """Qwen4-35B-A3B through mote (owner 2026-12-11): Apple Silicon with macOS 26 or later; offered, never suggested
    while mote calls itself an experiment."""
    if not m.apple_silicon or (m.macos_major and m.macos_major < 26):
        return None
    ram = m.ram_mb / 1024 if m.ram_mb else 16
    budget = int(ram * (2 / 3 if ram <= 36 else 3 / 4) * 0.8) * (1 << 30) / 1e9
    name, _, size = _MOTE_PACKS[0]
    for pack in _MOTE_PACKS:
        if pack[1] + 1.98 <= budget:
            name, _, size = pack
    return Offer(id="mote-qwen4", label="Language model Qwen4-35B-A3B through mote (experimental)",
                 what=f"A larger language model that also reads images, on the Mac's GPU through mote (Zig + Metal); "
                      f"this Mac gets {name}; a separate plugin from github.com/geonom/ai-serve-mote",
                 size_gb=size, license="Apache-2.0 (Qwen4) / MIT (mote)",
                 plugin="ai-serve-mote", git="https://github.com/geonom/ai-serve-mote", setup=("setup.sh",))


def offers(m: Machine) -> List[Offer]:
    tts_provider = "chatterbox-mlx" if m.apple_silicon else "chatterbox"
    tts_size = 2.8 if m.apple_silicon else (6.5 if m.nvidia else 4.0)
    stt_size = 8.0 if m.nvidia else 2.0
    return [
        _gemma("12B", 6.7, 0.2),
        _gemma("E4B", 4.2, 1.0),
        _gemma("E2B", 2.6, 1.0),
        Offer(id="tts-chatterbox", label="Speech output (Chatterbox Multilingual)",
              what="Reads text aloud in many languages, with a cloned voice" + (" -- through MLX" if m.apple_silicon else ""),
              size_gb=tts_size, license="MIT", plugin="ai-serve-tts", git="https://github.com/geonom/ai-serve-tts",
              setup=(f"providers/{tts_provider}/setup.sh", "--download")),
        Offer(id="tts-piper", label="Fast speech output on the CPU (Piper)",
              what="Reads text aloud quickly without a GPU (a Raspberry Pi too); fixed voices -- German Thorsten, "
                   "English LJSpeech, more in Downloads --, no cloning; a separate plugin from github.com/geonom/ai-serve-piper",
              size_gb=0.3, license="MIT (plugin, voices) / GPL-3.0 (Piper, run as its own program)",
              plugin="ai-serve-piper", git="https://github.com/geonom/ai-serve-piper",
              setup=("setup.sh", "--voices", "de_DE-thorsten-medium,en_US-ljspeech-medium")),
        Offer(id="stt-whisper", label="Speech recognition (Whisper)",
              what=("Transcribes recordings (mlx-whisper large-v3-turbo on the Mac's GPU, new and not yet tried on a Mac; "
                    "WhisperX medium on the CPU as the fallback)" if m.apple_silicon
                    else "Transcribes recordings (WhisperX " + ("large-v3-turbo)" if m.nvidia else "medium) -- on the CPU"))
                   + "; telling speakers apart with pyannote needs a Hugging Face token (HF_TOKEN, see docs/install.md)"
                   + ("; without a token: MOSS-Transcribe or Nemotron from Downloads" if m.nvidia else ""),
              size_gb=stt_size, license="BSD-2 / MIT", plugin="ai-serve-stt", git="https://github.com/geonom/ai-serve-stt",
              setup=("setup.sh", "--download")),
        # text in scans and photos of pages on the CPU (owner 2026-12-12: minimal CPU ways); /api/ocr takes it for plain
        # text when there is no GPU
        Offer(id="ocr-text", label="Text recognition in scans (OCR)",
              what="Reads the text in scans and photos of pages on the CPU, about half a second per page (RapidOCR); "
                   "a separate plugin from github.com/geonom/ai-serve-ocr",
              size_gb=0.4, license="AGPL-3.0 (plugin) / Apache-2.0 (RapidOCR, models)",
              plugin="ai-serve-ocr", git="https://github.com/geonom/ai-serve-ocr", setup=("setup.sh",)),
        Offer(id="image-iris", label="Images from text (Iris-3B Turbo)",
              what="Images from descriptions in ~5-15 s; English lettering in images comes out clean, German does not",
              size_gb=5.5, license="Apache-2.0", plugin="ai-serve-sd", git="https://github.com/geonom/ai-serve-sd", setup=("setup.sh", "--models")),
        _comfyui(m),
        # faces and objects in photos (/v1/vision/analyze); offered since every plugin has its own repository (owner,
        # 2026-12-03), not suggested: few setups need it
        Offer(id="vision-faces", label="Faces and objects in photos (vision)",
              what="Finds faces (YuNet) and tells them apart (AuraFace), finds objects -- /v1/vision/analyze",
              size_gb=0.5, license="Apache-2.0 / MIT (models)", plugin="ai-serve-vision", git="https://github.com/geonom/ai-serve-vision",
              setup=("setup.sh",)),
    ] + [x for x in (_mote(m),) if x]


def exclusive_groups() -> List[Tuple[str, ...]]:
    """Offers of which at most one makes sense (the Gemma sizes)."""
    return [("llm-gemma-12b", "llm-gemma-e4b", "llm-gemma-e2b")]


def describe(m: Machine) -> str:
    """One line: what the setup found."""
    parts = [f"{m.system} {m.machine}"]
    if m.nvidia:
        parts[0] += (", NVIDIA GPU" + ("s " if len(m.gpus_mb) > 1 else " ")
                     + " + ".join(f"{g / 1024:.1f}" for g in m.gpus_mb) + " GB") if m.gpus_mb else ", NVIDIA GPU"
    elif m.apple_silicon:
        parts[0] += f" (Apple Silicon, ~{m.gpu_gb:.0f} GB for the GPU)" if m.gpu_gb else " (Apple Silicon)"
    else:
        parts[0] += ", no NVIDIA GPU"
    if m.ram_mb:
        parts.append(f"RAM {round(m.ram_mb / 1024)} GB")
    if m.disk_free_gb:
        parts.append(f"{m.disk_free_gb:.0f} GB free")
    return ", ".join(parts)


def recommend(m: Machine) -> List[Tuple[str, bool, str]]:
    """(offer id, suggested?, why) for every offer, in offer order: exactly one language model; the rest by GPU
    memory (Piper instead of Chatterbox without a GPU); then cut to the free disk space (language model first, then
    speech recognition, speech output, image editing, Iris)."""
    gpu = m.gpu_gb
    known = gpu is not None
    on_gpu = f"{gpu:.1f} GB on the GPU" if known else ""
    cpu_only = not m.nvidia and not m.apple_silicon
    if known and gpu >= 12:
        llm, why_llm = "llm-gemma-12b", f"fits in {on_gpu} -- the most capable one here"
    elif known and gpu >= 6:
        llm, why_llm = "llm-gemma-e4b", f"fits in {on_gpu}; the 12B needs ~12 GB"
    elif known and cpu_only:
        llm, why_llm = "llm-gemma-e2b", "no GPU: on the CPU the smallest one answers fastest"
    elif known:
        llm, why_llm = "llm-gemma-e2b", f"only {on_gpu}"
    else:
        llm, why_llm = "llm-gemma-e4b", "the usual choice (GPU memory not measured)"
    want: Dict[str, Tuple[bool, str]] = {}
    ram_gb = round(m.ram_mb / 1024) if m.ram_mb else None
    small_mac = m.apple_silicon and ram_gb is not None and ram_gb <= 16   # one memory for system, model and speech
    if cpu_only:
        want["tts-chatterbox"] = (False, "very slow on the CPU -- better on a GPU or a Mac")
    elif small_mac:
        want["tts-chatterbox"] = (False, f"with {ram_gb} GB of memory Chatterbox (~3 GB through MLX) would push the "
                                         f"language model out -- Piper is suggested instead")
    elif not known or gpu >= 5:
        want["tts-chatterbox"] = (True, "runs on the GPU" + (f" ({on_gpu})" if known else ""))
    else:
        want["tts-chatterbox"] = (False, f"needs ~5 GB on the GPU, {on_gpu} here")
    if cpu_only:
        want["tts-piper"] = (True, "no GPU needed: fast on the CPU")
    elif known and gpu < 5:
        want["tts-piper"] = (True, f"Chatterbox needs ~5 GB on the GPU, {on_gpu} here; Piper runs on the CPU")
    elif small_mac:
        want["tts-piper"] = (True, f"fast on the CPU, leaves the {ram_gb} GB to the language model")
    else:
        want["tts-piper"] = (False, "Chatterbox is suggested here (cloned voices); Piper can be added any time")
    want["stt-whisper"] = (True, "runs on the GPU" if m.nvidia else
                           "on a Mac through MLX" if m.apple_silicon else "Whisper medium also runs on the CPU, slower")
    want["ocr-text"] = ((True, "no GPU: reads scans on the CPU, the document model would be slow here") if cpu_only
                        else (False, "the document model reads pages on the GPU; add this for plain text any time"))
    want["vision-faces"] = (False, "only needed for face and object analysis -- add it any time")
    want["mote-qwen4"] = (False, "mote calls itself an experiment -- tick it to try it")
    if m.nvidia and known and gpu >= 12:
        want["image-comfyui"] = (True, f"both image editors fit ({on_gpu})")
    elif m.nvidia and known and gpu >= 8:
        want["image-comfyui"] = (True, f"the smaller editor (FLUX.2 [klein]) fits in {on_gpu}; Qwen-Image-Edit wants ~12 GB")
    elif m.apple_silicon:
        want["image-comfyui"] = (False, "Z-Image runs on a Mac (tried on an M5 Pro), editing is untried there; "
                                        "Iris makes images from text faster")
    else:
        want["image-comfyui"] = (False, "needs an NVIDIA GPU with ~8 GB" + (f", {on_gpu} here" if known and m.nvidia else ""))
    if cpu_only:
        want["image-iris"] = (False, "on the CPU about 3 minutes per image (768x768) -- tick it if that is fine")
    elif known and gpu < 6:
        want["image-iris"] = (False, f"needs ~6 GB on the GPU, {on_gpu} here")
    else:
        want["image-iris"] = (True, "fast images from text" + (f" ({on_gpu})" if known else ""))

    sizes = {o.id: o.size_gb for o in offers(m)}
    budget = m.disk_free_gb - DISK_RESERVE_GB if m.disk_free_gb else None
    used = 0.0
    if budget is not None:   # a smaller language model when even it doesn't fit
        sizes_llm = ["llm-gemma-12b", "llm-gemma-e4b", "llm-gemma-e2b"]
        while sizes[llm] > budget and llm != sizes_llm[-1]:
            llm = sizes_llm[sizes_llm.index(llm) + 1]
            why_llm = f"the smaller one: only {m.disk_free_gb:.0f} GB free on the disk"
    used += sizes[llm]
    for oid in ("stt-whisper", "tts-chatterbox", "tts-piper", "ocr-text", "image-comfyui", "image-iris"):
        yes, why = want[oid]
        if oid == "image-iris" and yes and want["image-comfyui"][0]:
            want[oid] = (False, "Z-Image in ComfyUI (image editing) already makes images from text")
            continue
        if yes and budget is not None and used + sizes[oid] > budget:
            want[oid] = (False, f"not enough disk space: {m.disk_free_gb:.0f} GB free, ~{sizes[oid]} GB needed "
                                f"after the rest (and {DISK_RESERVE_GB} GB kept free)")
            continue
        if yes:
            used += sizes[oid]
    rows = []
    for o in offers(m):
        if o.id.startswith("llm-"):
            rows.append((o.id, o.id == llm, why_llm if o.id == llm else "another size fits this machine better"))
        else:
            rows.append((o.id, *want[o.id]))
    return rows


CPU_SET = ("llm-gemma-e2b", "stt-whisper", "tts-piper", "ocr-text")      # in the order the disk is shared out
_NOT_IN_CPU_SET = {
    "tts-chatterbox": "needs a graphics card or a Mac to be quick -- not in the CPU-only set",
    "image-comfyui": "needs a graphics card -- not in the CPU-only set",
    "image-iris": "on the CPU about 3 minutes per image (768x768) -- tick it if that is fine",
    "vision-faces": "not in the minimal set -- add it any time",
    "mote-qwen4": "uses the Mac's graphics -- not in the CPU-only set",
}


def cpu_profile(m: Machine) -> List[Tuple[str, bool, str]]:
    """(offer id, in it?, why) for the CPU-only profile (owner 2026-12-12): the smallest set that runs well without a
    graphics card -- Gemma 4 E2B, Piper, Whisper, text recognition -- the same on every machine, cut to the free
    disk like recommend(). Speeds measured 2026-12-12 on a 6-core Ryzen 5 5600X."""
    sizes = {o.id: o.size_gb for o in offers(m)}
    why = {"llm-gemma-e2b": "the smallest language model: answers ~26 tokens per second on a 6-core CPU",
           "tts-piper": "speech output on the CPU, about half a second per sentence",
           "stt-whisper": ("transcription through MLX" if m.apple_silicon else
                           "transcription on the GPU here" if m.nvidia else
                           "transcription with Whisper medium on the CPU, ~3x faster than real time"),
           "ocr-text": "reads scans on the CPU, about half a second per page"}
    budget = m.disk_free_gb - DISK_RESERVE_GB if m.disk_free_gb else None
    used, keep = 0.0, {}
    for oid in CPU_SET:
        if budget is not None and used + sizes[oid] > budget and oid != CPU_SET[0]:
            keep[oid] = (False, f"not enough disk space: {m.disk_free_gb:.0f} GB free, ~{sizes[oid]} GB needed "
                                f"after the rest (and {DISK_RESERVE_GB} GB kept free)")
            continue
        used += sizes[oid]
        keep[oid] = (True, why[oid])
    rows = []
    for o in offers(m):
        if o.id in keep:
            rows.append((o.id, *keep[o.id]))
        elif o.id.startswith("llm-"):
            rows.append((o.id, False, "larger -- on the CPU the smallest one answers fastest"))
        else:
            rows.append((o.id, False, _NOT_IN_CPU_SET.get(o.id, "not in the CPU-only set")))
    return rows


PROFILES = ("cpu", "recommended")


def profile(name: str, m: Machine) -> List[str]:
    """The offer ids of a named profile, in offer order."""
    if name == "cpu":
        return [oid for oid, yes, _ in cpu_profile(m) if yes]
    if name == "recommended":
        return [oid for oid, yes, _ in recommend(m) if yes]
    raise ValueError(f"profile: {', '.join(PROFILES)}")


def validate_choice(chosen: List[str], m: Machine) -> List[str]:
    """Known ids, at most one per exclusive group; returns them in offer order."""
    by_id = {o.id: o for o in offers(m)}
    unknown = [c for c in chosen if c not in by_id]
    if unknown:
        raise ValueError(f"unknown offer(s): {', '.join(unknown)} (known: {', '.join(by_id)})")
    for group in exclusive_groups():
        if sum(1 for c in chosen if c in group) > 1:
            raise ValueError(f"choose one of {', '.join(group)}")
    return [o.id for o in offers(m) if o.id in chosen]


def env_updates(chosen: List[Offer], llama_server: Optional[str]) -> Dict[str, str]:
    """What the installer writes into ai-serve.local.env."""
    out: Dict[str, str] = {}
    if llama_server:
        out["LLAMA_SERVER_BIN"] = llama_server
    chat = next((o.chat_model for o in chosen if o.chat_model), None)
    if chat:
        out["DEFAULT_CHAT_MODEL"] = chat
    return out


def merge_env(text: str, updates: Dict[str, str]) -> str:
    """Set KEY=value lines in an env file's text: existing keys are replaced in place, new ones appended; comments
    and other keys stay."""
    lines = text.splitlines()
    done = set()
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in updates:
            lines[i] = f"{key}={updates[key]}"
            done.add(key)
    lines += [f"{k}={v}" for k, v in updates.items() if k not in done]
    return "\n".join(lines) + "\n"
