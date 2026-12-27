"""TTS, STT, voice listing, ComfyUI management, and image generation routes."""
import asyncio
import base64
from collections import OrderedDict
import glob
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Literal, Optional

import aiohttp
import httpx
from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticUndefined

from backend.config import DEFAULT_TTS_ENGINE, DEFAULT_TTS_VOICE, LOGS_DIR
from backend import stt_client, tts_client
from backend.state import state

logger = logging.getLogger("ai-serve-ui.media")
router = APIRouter()

_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_VOICES_DIR = os.path.join(_PROJECT_DIR, "voices")
# synthetic reference voices (backend/synthetic_voices.py): the only clips apps get to pick
SYNTHETIC_VOICES_FILE = os.environ.get("SYNTHETIC_VOICES_FILE") or os.path.join(_VOICES_DIR, "synthetic.json")
# each person's own voices (backend/voice_library.py)
VOICE_LIBRARY_DIR = os.environ.get("VOICE_LIBRARY_DIR") or os.path.join(_PROJECT_DIR, "voice_library")
# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class TTSGenerateRequest(BaseModel):
    text: str
    # Defaulted (was required) so the OpenAI-compatible /v1/audio/speech shim and any
    # caller that doesn't care about language can omit it. OmniVoice wants a short code
    # ("en", "de"); for engine="qwen3" a code here is mapped to the full name it needs.
    language: str = "en"
    engine: Optional[str] = Field(
        None,
        description="Which TTS engine. Omit to use the server default (DEFAULT_TTS_ENGINE, normally "
                     "'cosyvoice'). Every engine runs in tts-serve (503 if it is unavailable). "
                     "Values: 'cosyvoice' (CosyVoice 3 -- clone + "
                     "free-form style via `variant`; Apache-2.0), 'omnivoice' (23 style "
                     "tags OR clone, never both; weights CC-BY-NC / non-commercial), 'qwen3' (3 "
                     "checkpoints via `variant`; Apache-2.0), 'chatterbox' (clone + expressiveness "
                     "knobs; MIT, output watermarked), 'voxcpm' (VoxCPM2 on Nano-vLLM -- clone, batches "
                     "concurrent requests, fastest; Apache-2.0). Engine-specific fields below are only read "
                     "for the engine they name.",
    )
    instruct: Optional[str] = Field(
        None,
        description="Natural-language voice/style description, used when no reference clip is given. "
                     "OmniVoice: an instruct-design tag. engine='qwen3': required for "
                     "variant='voice_design', optional style layer for variant='custom_voice'.",
    )
    ref_audio_base64: Optional[str] = Field(
        None,
        description="Voice cloning: base64-encoded reference audio to clone. Supported by OmniVoice "
                     "and by engine='qwen3' variant='base'. Alternative to ref_voice_path.",
    )
    ref_voice_path: Optional[str] = Field(
        None,
        description="Voice cloning: path to a preset reference voice, must resolve inside voices/. "
                     "Supported by OmniVoice and by engine='qwen3' variant='base'.",
    )
    voice: Optional[str] = Field(
        None, max_length=60,
        description="A synthetic voice from GET /v1/audio/models (`synthetic:<id>`, listed under each cloning "
                    "mode's `voices`): its clip in this request's language and its transcript become the reference.",
    )
    ref_text: Optional[str] = Field(
        None,
        description="Transcript of the reference audio used for cloning. OmniVoice: optional -- "
                     "WhisperX auto-transcribes when omitted. engine='qwen3' variant='base': REQUIRED.",
    )
    # --- engine='qwen3' / engine='cosyvoice' ---
    variant: Optional[str] = Field(
        None,
        description="engine='qwen3': 'base' (default) zero-shot cloning (ref_audio + ref_text; "
                     "delivery copied as-is, `instruct` is a no-op), 'voice_design' (voice from "
                     "`instruct`, no reference), 'custom_voice' (preset `speaker` + optional `instruct`). "
                     "engine='cosyvoice': 'zero_shot' (default) cloning (ref_audio + ref_text), "
                     "'instruct' cloning WITH free-form style `instruct` (langsam/ärgerlich/... "
                     "supported), 'cross_lingual' cloning (ref_audio only, no ref_text). "
                     "Ignored for OmniVoice and Chatterbox.",
    )
    speaker: Optional[str] = Field(
        None,
        description="engine='qwen3', variant='custom_voice' only, required there: one of the 9 "
                     "preset timbres (Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, "
                     "Ono_Anna, Sohee). Ignored otherwise.",
    )
    # --- engine='chatterbox' only (and temperature is also forwarded to cosyvoice) ---
    exaggeration: Optional[float] = Field(
        None, description="engine='chatterbox' only: expressiveness, ~0..1 (default ~0.5). Higher = more dramatic/emotive.",
    )
    cfg_weight: Optional[float] = Field(
        None, description="engine='chatterbox': classifier-free-guidance weight (default ~0.5). Lower + higher exaggeration = more expressive, looser pacing. "
                          "engine='voxcpm': forwarded as cfg_value (default 2.0).",
    )
    temperature: Optional[float] = Field(
        None, description="engine='chatterbox' (and forwarded to engine='cosyvoice'): sampling temperature.",
    )
    params: Optional[Dict[str, float]] = Field(
        None,
        description="Numeric engine params by name, as the engine lists them in GET /v1/audio/models "
                    "(modes[].params); tts-serve refuses names the engine doesn't take. The older top-level "
                    "temperature/exaggeration/cfg_weight fields still work and are merged in.",
    )
    response_format: Optional[str] = "json"

    @field_validator("params")
    @classmethod
    def _param_names(cls, v):
        if v is not None:
            if len(v) > 16 or any(not re.match(r"^[a-z][a-z0-9_]{0,31}$", k) for k in v):
                raise ValueError("params: at most 16, names of lowercase letters, digits and _")
        return v
    # Mirrors llama-server instances' own keep_alive convention (see get_or_load_model()) --
    # idle seconds before the engine auto-unloads. Reset on every generate call, same pattern.
    # 60s (not llama-server's 300s default) -- a TTS call is a one-shot, seconds-long
    # request, not a multi-turn chat session someone keeps coming back to, so there's
    # much less reason to hold the VRAM/RAM warm on the chance of an imminent follow-up
    # call. Still fully overridable per-request for a caller who knows it'll batch many
    # calls back-to-back and wants to avoid repeated cold-load overhead in between.
    keep_alive: Optional[int] = 60


class Qwen3TTSGenerateRequest(BaseModel):
    text: str
    variant: str = Field(
        "base",
        description="Which Qwen3-TTS checkpoint to use: 'base' (Qwen3-TTS-12Hz-1.7B-Base -- 3-second "
                     "reference-audio voice cloning, needs ref_audio_base64/ref_voice_path + ref_text), "
                     "'voice_design' (Qwen3-TTS-12Hz-1.7B-VoiceDesign -- natural-language voice description "
                     "via instruct), or 'custom_voice' (Qwen3-TTS-12Hz-1.7B-CustomVoice -- one of 9 preset "
                     "premium timbres via speaker, with an optional style instruct on top). Only one variant "
                     "is held in VRAM at a time -- requesting a different variant than the one currently "
                     "loaded unloads it and loads the new one (see CLAUDE.md's Qwen3-TTS section).",
    )
    language: str = Field(
        "English",
        description="Full language name (English, Chinese, Japanese, Korean, German, French, Russian, "
                     "Portuguese, Spanish, Italian) or 'Auto'.",
    )
    ref_audio_base64: Optional[str] = Field(None, description="variant='base' only: base64-encoded reference audio to clone.")
    ref_voice_path: Optional[str] = Field(None, description="variant='base' only: path to a preset reference voice, must resolve inside voices/.")
    ref_text: Optional[str] = Field(None, description="variant='base' only: transcript of the reference audio -- required alongside ref_audio_base64/ref_voice_path.")
    instruct: Optional[str] = Field(
        None,
        description="variant='voice_design': required natural-language description of the target voice "
                     "(timbre/emotion/prosody). variant='custom_voice': optional style-control instruction "
                     "layered on top of the chosen speaker. Unused for variant='base'.",
    )
    speaker: Optional[str] = Field(
        None,
        description="variant='custom_voice' only, required: one of the 9 preset timbres -- Vivian, Serena, "
                     "Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee.",
    )
    response_format: Optional[str] = "json"
    # Same idle-unload convention and 60s default as TTSGenerateRequest.keep_alive --
    # see that field's comment for why 60s rather than llama-server's 300s. This
    # endpoint is deprecated in favor of /api/tts/generate (engine="qwen3"), which
    # always forwards its own TTSGenerateRequest.keep_alive here regardless of this
    # default -- this default only matters for a caller still hitting this endpoint
    # directly.
    keep_alive: Optional[int] = 60


class KnownSpeaker(BaseModel):
    label: str
    embedding: List[float]


class STTTranscribeRequest(BaseModel):
    engine: Optional[str] = Field(
        None, pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$",
        description="Omitted: DEFAULT_STT_ENGINE, else the transcription plugins' default (stt-serve: whisperx). "
                    "Any engine id from GET /v1/audio/models; stt-serve's: "
                    "'whisperx' (WhisperX + word alignment, diarization via diarize_backend) or 'moss' "
                    "(MOSS-Transcribe-Diarize 0.9B in stt-serve: text, speakers and timestamps in one pass, up to "
                    "90 minutes, no word timestamps; return_embeddings/known_speakers work with diarize=true and "
                    "use the same voice-embedding model as 'whisperx', so embeddings match across engines).",
    )
    hotwords: Optional[List[str]] = Field(
        None,
        description="engine 'moss' only: up to 50 terms (names, jargon) the model should spell this way; "
                    "1-40 characters each, no brackets or line breaks.",
    )
    audio_base64: Optional[str] = Field(
        None,
        description="Base64-encoded audio -- or video (e.g. MP4/MOV/MKV) -- data to transcribe. Decoding goes "
                     "through ffmpeg (via whisperx.load_audio()), which probes actual byte content rather than "
                     "any filename/extension, so a video container's audio track is extracted transparently; "
                     "no separate video-to-audio step is needed before calling this.",
    )
    audio_path: Optional[str] = Field(
        None,
        description="Path to a local audio or video file to transcribe (same video support as audio_base64 -- "
                     "ffmpeg content-sniffs regardless of extension). Must resolve inside the voices/ directory.",
    )
    keep_alive: Optional[int] = Field(
        300, description="Idle seconds before WhisperX auto-unloads. Reset on every transcribe call.",
    )
    diarize: bool = Field(
        False,
        description="Label each segment with a speaker ('SPEAKER_00', 'SPEAKER_01', ...) using "
                     "pyannote.audio speaker diarization (via whisperx.diarize). Lazy-loads a second "
                     "in-process model on first use -- same venv as WhisperX, no extra install "
                     "(runs in stt-serve, like everything STT). See stt-serve's HF_TOKEN "
                     "if the diarization model needs one.",
    )
    diarize_backend: str = Field(
        "whisperx",
        description="diarize=true only: 'whisperx' (default, pyannote.audio via whisperx.diarize) or "
                     "'nemotron' (nvidia/Nemotron-3-Diarization, an isolated-venv subprocess worker -- "
                     "see stt-serve's nemotron/setup.sh). Word-level "
                     "alignment (for per-word, not just per-segment, speaker labels) still runs via "
                     "WhisperX either way -- only the diarization step itself differs. The nemotron "
                     "backend does NOT support return_embeddings/known_speakers (Nemotron doesn't "
                     "produce comparable speaker embeddings); num_speakers/min_speakers/max_speakers "
                     "are honored only approximately (see stt-serve's nemotron/worker.py docstring) "
                     "since the model has no native "
                     "expect-exactly-N-speakers input, unlike pyannote's own num_speakers.",
    )
    num_speakers: Optional[int] = Field(
        None, description="diarize=true only: exact speaker count, if known -- most accurate.",
    )
    min_speakers: Optional[int] = Field(
        None, description="diarize=true only: lower bound on speaker count (ignored if num_speakers is set).",
    )
    max_speakers: Optional[int] = Field(
        None, description="diarize=true only: upper bound on speaker count (ignored if num_speakers is set).",
    )
    language: Optional[str] = Field(
        None,
        description="ISO 639-1 code (e.g. 'de', 'en') to pin the transcription language. Omit to "
                     "auto-detect from the first 30s of audio (WhisperX's own default) -- but "
                     "auto-detect is unreliable right after a cold model load (confirmed live: the "
                     "same German clip came back as a fluent-English translation on the first call "
                     "after load, correct German on the next) and small Whisper models can drift "
                     "into translating non-English speech into English even with task='transcribe' "
                     "forced. A caller that already knows the spoken language should always pass it.",
    )
    audio_base64_list: Optional[List[str]] = Field(
        None,
        description="Alternative to audio_base64: several independently-encoded audio containers, "
                     "each decoded on its own (ffmpeg content-sniffs each, so they needn't share a "
                     "format) then concatenated as PCM into one clip before transcribing/diarizing. "
                     "For a caller assembling audio from multiple short chunks (e.g. a live-streaming "
                     "session) where any single chunk is too short for a reliable speaker embedding -- "
                     "see return_embeddings. Takes priority over audio_base64/audio_path if given.",
    )
    return_embeddings: bool = Field(
        False,
        description="diarize=true only: return a speaker embedding (pyannote's own, same space its "
                     "diarization clustering already uses -- no extra model) per detected speaker, as "
                     "speaker_embeddings: {label: [floats]} in the response. Persist these and pass "
                     "them back as known_speakers on a later call to recognize the same person across "
                     "separate recordings -- diarization's own SPEAKER_00-style labels are only stable "
                     "*within* one call. Embeddings are unreliable from very short audio (confirmed: a "
                     "single real speaker gets missed entirely at 4s, clean separation from ~8s on) -- "
                     "see the duration_s/warning fields in the response.",
    )
    known_speakers: Optional[List[KnownSpeaker]] = Field(
        None,
        description="diarize=true only: a roster of previously-enrolled {label, embedding} pairs "
                     "(embedding from a prior call's return_embeddings=true response) to match "
                     "detected speakers against via cosine similarity. Each segment gets similarity "
                     "(best score against the roster, even below match_threshold), matched (bool), "
                     "and matched_label; a match also replaces that speaker's generic SPEAKER_00-style "
                     "label with matched_label everywhere in the response (segments and transcript).",
    )
    match_threshold: float = Field(
        0.7, description="known_speakers only: minimum cosine similarity to count as a match.",
    )


class LiveSTTStartRequest(BaseModel):
    language: Optional[str] = Field(None, description="Same as STTTranscribeRequest.language -- pin it if known.")
    diarize: bool = Field(False, description="Diarize each finalized segment, same as STTTranscribeRequest.diarize.")
    diarize_backend: str = Field("whisperx", description="Same as STTTranscribeRequest.diarize_backend.")
    silence_ms: int = Field(
        1200,
        description="Trailing silence (ms) that ends an utterance and finalizes it into a segment. "
                     "Lower it for lively conversation where a long fixed threshold never flushes "
                     "(a reported real case: 1200ms never flushed at all in fast back-and-forth "
                     "dialogue; 400ms did) -- there's no one right value, it trades off segment "
                     "responsiveness against clipping a speaker's own mid-sentence pause.",
    )
    keep_alive: int = Field(
        600,
        description="Idle seconds (no /chunk or /poll call) before this session force-finalizes "
                     "any pending audio and is dropped, same as the family="
                     "always-something-cleans-up-an-abandoned-resource convention elsewhere in this API "
                     "(TTS/STT model keep_alive). A client that calls /stop itself doesn't need to rely "
                     "on this at all.",
    )
    return_embeddings: bool = Field(False, description="Same as STTTranscribeRequest.return_embeddings, applied to every finalized segment's diarization.")
    known_speakers: Optional[List[KnownSpeaker]] = Field(None, description="Same as STTTranscribeRequest.known_speakers.")
    match_threshold: float = Field(0.7, description="Same as STTTranscribeRequest.match_threshold.")


class LiveSTTChunkRequest(BaseModel):
    session_id: str
    audio_base64: str = Field(
        ..., description="One chunk of audio (any container ffmpeg can sniff). Appended to the "
                          "session's buffer; finalization into a segment happens automatically, "
                          "here and on /poll, whenever trailing silence crosses silence_ms.",
    )


class LiveSTTSettingsRequest(BaseModel):
    session_id: str
    silence_ms: Optional[int] = None
    keep_alive: Optional[int] = None


class LiveSTTStopRequest(BaseModel):
    session_id: str


class OpenAISpeechRequest(BaseModel):
    model: str
    input: str
    voice: str
    response_format: Optional[str] = "mp3"
    speed: Optional[float] = 1.0
    # Not part of OpenAI's schema -- an optional extension so callers can synthesize
    # non-English text on the language-aware engines (qwen3 maps it to its full
    # language name, chatterbox passes it as language_id). Omitted -> "en", as before.
    language: Optional[str] = None
    # extension: fixes the random draw of engines that take a `seed` param (Qwen3: a designed voice --
    # same description + seed = the same voice, other seeds = other voices)
    seed: Optional[int] = Field(None, ge=0, le=2147483647)
    # extension: a speech-to-speech model (`model` = its GGUF, e.g. LFM3-Omni) streams its WAV as it is made
    stream: Optional[bool] = None
    # extension (2026-12-19): the engine's numeric params as on /api/tts/generate (GET /v1/audio/models lists them per
    # mode) -- e.g. OmniVoice's num_step: 8 decodes a short phrase in 0.3 s instead of 1.2 s; `seed` joins them
    params: Optional[Dict[str, float]] = None


class ImageLora(BaseModel):
    """One LoRA for /v1/images: a name from GET /v1/images/loras and how strongly it applies."""
    name: str = Field(..., min_length=1, max_length=300)
    strength: float = Field(1.0, ge=-2.0, le=2.0)


MAX_IMAGE_LORAS = 4


class ImageGenerationRequest(BaseModel):
    prompt: str
    n: Optional[int] = 1
    size: Optional[str] = "1024x1024"
    response_format: Optional[str] = "url"
    # extensions: layout = elements with a relative box [left, top, right, bottom] in 0..1 (models with `layout`,
    # e.g. MOSS-Image in the comfyui-moss plugin);
    # other models come from image plugins (backend/plugins/images.py; e.g. Iris in sd-serve)
    model: Optional[str] = None
    layout: Optional[List[Dict[str, Any]]] = None
    seed: Optional[int] = None
    steps: Optional[int] = None
    # extension: an aspect ratio from GET /v1/images/models instead of `size`; each provider turns it into a
    # size it was trained for (the image plugin decides)
    aspect_ratio: Optional[str] = None
    # extension: a medium (one of the model row's `media`) + a brief {texts, scene, style, must_not} instead of a
    # layout -- the plugin's prompt enhancer builds the layout (image-serve's MOSS-Image)
    medium: Optional[str] = None
    brief: Optional[Dict[str, Any]] = None
    # extension: LoRAs from GET /v1/images/loras, for models whose /v1/images/models row says `loras: true`
    loras: Optional[List[ImageLora]] = Field(None, max_length=MAX_IMAGE_LORAS)


class ImageGenerationResponseDataItem(BaseModel):
    url: Optional[str] = None
    b64_json: Optional[str] = None


class ImageGenerationResponse(BaseModel):
    created: int
    data: List[ImageGenerationResponseDataItem]


# ---------------------------------------------------------------------------
# Diffusion model / LoRA listing
# ---------------------------------------------------------------------------

@router.get("/api/voices", summary="List local reference voices")
async def list_voices():
    if not os.path.exists(_VOICES_DIR):
        return {"voices": []}
    files = glob.glob(os.path.join(_VOICES_DIR, "*.wav")) + glob.glob(os.path.join(_VOICES_DIR, "*.mp3"))
    voices = []
    for f in files:
        name = os.path.basename(f)
        base_name = os.path.splitext(name)[0]
        txt_path = os.path.join(_VOICES_DIR, f"{base_name}.txt")
        transcript = ""
        if os.path.exists(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as tf:
                    transcript = tf.read().strip()
            except Exception as e:
                logger.error(f"Failed to read transcription file {txt_path}: {e}")
        voices.append({"name": name, "path": os.path.abspath(f), "transcript": transcript})
    voices.sort(key=lambda x: x["name"].lower())
    return {"voices": voices}


# ---------------------------------------------------------------------------
# TTS reference audio (voices/ stays the gateway's)
# ---------------------------------------------------------------------------

def _resolve_ref_audio(req: "TTSGenerateRequest") -> tuple[Optional[str], Optional[str]]:
    """(path, temp_path_to_delete). ref_voice_path must resolve inside voices/;
    ref_audio_base64 is written to a NamedTemporaryFile the caller must clean up."""
    if req.ref_voice_path:
        voices_dir_abs = os.path.abspath(_VOICES_DIR)
        target_path = os.path.abspath(req.ref_voice_path)
        if not target_path.startswith(voices_dir_abs):
            raise HTTPException(status_code=400, detail="Invalid voice path.")
        return target_path, None
    if req.ref_audio_base64:
        import tempfile
        data = base64.b64decode(req.ref_audio_base64)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(data)
        tmp.close()
        return tmp.name, tmp.name
    return None, None


def _default_ref_voice() -> tuple[Optional[str], Optional[str]]:
    """(path, transcript) for DEFAULT_TTS_VOICE -- the reference a clone engine uses
    when the caller supplies none. Transcript is read from the file's .txt sidecar
    (CosyVoice zero_shot needs it). Returns (None, None) if the file can't be found."""
    name = DEFAULT_TTS_VOICE
    p = name if os.path.isabs(name) else os.path.join(_VOICES_DIR, name)
    if not os.path.isfile(p) and os.path.isdir(_VOICES_DIR):
        stem = os.path.splitext(name)[0].lower()
        match = next((f for f in sorted(os.listdir(_VOICES_DIR)) if f.lower().startswith(stem)), None)
        p = os.path.join(_VOICES_DIR, match) if match else p
    if not os.path.isfile(p):
        return None, None
    txt_path = os.path.splitext(p)[0] + ".txt"
    transcript = None
    if os.path.isfile(txt_path):
        try:
            transcript = open(txt_path, encoding="utf-8").read().strip() or None
        except Exception:
            pass
    return p, transcript


def _normalize_ref_audio(path: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Loudness-normalise a reference clip before cloning. Many voices/ presets are
    recorded well below the others -- the '- Interview' rips sit ~8-14 dB quieter
    than the audiobook clips -- and CosyVoice/Chatterbox match the reference's
    loudness and SNR, so a quiet reference produces a quiet, hissy clone that reads
    as pure noise. One-pass ffmpeg `loudnorm` to ~-18 LUFS, mono 24 kHz.

    Returns (path_to_use, temp_path_to_delete). On any failure (no ffmpeg, odd
    input) returns the original path with no temp, so cloning still proceeds."""
    if not path:
        return path, None
    import tempfile
    out = None
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        out = tmp.name
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path,
             "-af", "loudnorm=I=-18:TP=-1.5:LRA=11", "-ar", "24000", "-ac", "1", out],
            capture_output=True, timeout=60,
        )
        if r.returncode == 0 and os.path.getsize(out) > 1024:
            return out, out
        logger.warning("reference-audio normalisation produced no output (%s); using the clip as-is",
                       (r.stderr or b"").decode("utf-8", "ignore")[:200])
    except Exception as e:
        logger.warning(f"reference-audio normalisation failed ({e}); using the clip as-is")
    if out and os.path.exists(out):
        try:
            os.remove(out)
        except Exception:
            pass
    return path, None


# A lasting reference clip (voices/, the voice library) normalised once, not on every call (2026-12-19: ffmpeg per
# call was part of ~0.5 s the gateway added to a short OmniVoice phrase). In memory only, keyed by the clip's real
# path, size and modification time -- a changed clip is normalised again; a caller's one-off upload is never kept.
_REFERENCE_CACHE: "OrderedDict[tuple, str]" = OrderedDict()
_REFERENCE_CACHE_MAX = 32


def _lasting_clip(path: str) -> bool:
    real = os.path.realpath(path)
    for root in (_VOICES_DIR, VOICE_LIBRARY_DIR):
        base = os.path.realpath(root)
        if real.startswith(base + os.sep):
            return True
    return False


def _reference_b64(path: str) -> str:
    """The clip as sent to tts-serve: loudness-normalised (_normalize_ref_audio), base64."""
    key = None
    if _lasting_clip(path):
        st = os.stat(path)
        key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
        cached = _REFERENCE_CACHE.get(key)
        if cached is not None:
            _REFERENCE_CACHE.move_to_end(key)
            return cached
    norm_path, norm_temp = _normalize_ref_audio(path)
    try:
        with open(norm_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
    finally:
        if norm_temp and os.path.exists(norm_temp):
            try:
                os.remove(norm_temp)
            except OSError:
                pass
    if key is not None:
        _REFERENCE_CACHE[key] = b64
        while len(_REFERENCE_CACHE) > _REFERENCE_CACHE_MAX:
            _REFERENCE_CACHE.popitem(last=False)
    return b64


# ---------------------------------------------------------------------------
# STT: runs in stt-serve
# ---------------------------------------------------------------------------
# WhisperX transcription, word alignment, diarization (pyannote in-process there,
# Nemotron in its own worker), speaker matching and live sessions live in stt-serve
# (the `stt` plugin, see docs/plugins.md), started on demand. This gateway
# keeps the request models (validation + API docs) and voices/: audio_path is
# resolved here (inside voices/ only) and sent as base64 -- stt-serve accepts no
# paths -- and the plain transcript is written here as the clip's .txt sidecar.


def _voices_path(path: str) -> str:
    voices_dir_abs = os.path.realpath(_VOICES_DIR)
    target = os.path.realpath(path)
    if os.path.commonpath([voices_dir_abs, target]) != voices_dir_abs or not os.path.isfile(target):
        raise HTTPException(status_code=400, detail="Invalid audio path.")
    return target


@router.post("/api/stt/transcribe", summary="Transcribe audio via WhisperX STT, optionally with speaker diarization")
async def transcribe_stt(req: STTTranscribeRequest):
    """Forwarded to stt-serve's /v1/transcribe (see its docs for diarization,
    speaker matching, language pinning). audio_path must lie inside voices/; its
    plain transcript is written next to it as <name>.txt (a TTS reference
    transcript elsewhere -- hence never speaker-labelled)."""
    body = req.model_dump(exclude={"audio_path"}, exclude_none=True)
    if req.audio_path and not (req.audio_base64 or req.audio_base64_list):
        target = _voices_path(req.audio_path)
        with open(target, "rb") as f:
            body["audio_base64"] = base64.b64encode(f.read()).decode()
    if not (body.get("audio_base64") or body.get("audio_base64_list")):
        raise HTTPException(status_code=400, detail="Must provide audio_base64, audio_base64_list, or audio_path")
    result = await stt_client.call("transcribe", "POST", json=body)
    plain = result.pop("plain_transcript", None)
    if req.audio_path and plain:
        txt_path = os.path.splitext(_voices_path(req.audio_path))[0] + ".txt"
        try:
            with open(txt_path, "w", encoding="utf-8") as tf:
                tf.write(plain)
        except OSError as write_err:
            logger.error(f"Failed to write transcript: {write_err}")
    return result


@router.get("/api/stt/diarize/backends", summary="List diarize_backend options and whether each is set up")
async def list_diarize_backends():
    """Derived from the plugin's catalog (the diarize_backend choices) and its status (what is loaded)."""
    view = await stt_client.call("catalog")
    st = await stt_client.status() or {}
    loaded = {w.get("id") for w in st.get("workers", []) if isinstance(w, dict)}
    held = {"whisperx": "stt-serve" in loaded, "nemotron": "nemotron" in loaded}
    backends: Dict[str, Any] = {}
    for e in (view or {}).get("engines", []):
        for f in e.get("fields", []) if isinstance(e, dict) else []:
            if isinstance(f, dict) and f.get("name") == "diarize_backend":
                for c in f.get("choices", []):
                    backends[c["value"]] = {"available": bool(c.get("available")), "loaded": held.get(c["value"], False),
                                            "description": c.get("label", "")}
    return {"backends": backends}


@router.post("/api/stt/unload", summary="Unload WhisperX (and diarization models), freeing VRAM/RAM")
async def unload_stt():
    return await stt_client.release("stt-serve")


@router.post("/api/stt/diarize/unload", summary="Unload just the pyannote diarization pipeline")
async def unload_diarize():
    return await stt_client.release("stt-serve")   # pyannote lives in the same worker as WhisperX


@router.post("/api/stt/diarize/nemotron/unload", summary="Unload the Nemotron-3-Diarization worker")
async def unload_nemotron_diarize_endpoint():
    return await stt_client.release("nemotron")


@router.post("/api/stt/live/start", summary="Start a live STT session (chunked, VAD-based incremental transcription)")
async def live_stt_start(req: LiveSTTStartRequest):
    return await stt_client.call("live", "POST", "/start", json=req.model_dump(exclude_none=True))


@router.post("/api/stt/live/chunk", summary="Append one audio chunk to a live STT session")
async def live_stt_chunk(req: LiveSTTChunkRequest):
    return await stt_client.call("live", "POST", "/chunk", json=req.model_dump())


@router.get("/api/stt/live/poll", summary="Poll a live STT session for newly finalized segments")
async def live_stt_poll(session_id: str, since: int = 0):
    return await stt_client.call("live", "GET", "/poll", params={"session_id": session_id, "since": since})


@router.post("/api/stt/live/stop", summary="Finalize and close a live STT session")
async def live_stt_stop(req: LiveSTTStopRequest):
    return await stt_client.call("live", "POST", "/stop", json=req.model_dump())


@router.patch("/api/stt/live/settings", summary="Update a live STT session's settings (e.g. silence_ms)")
async def live_stt_settings(req: LiveSTTSettingsRequest):
    return await stt_client.call("live", "PATCH", "/settings", json=req.model_dump(exclude_none=True))


@router.get("/api/stt/live/sessions", summary="List active live STT sessions")
async def live_stt_sessions_list():
    return await stt_client.call("live", "GET", "/sessions")


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TTS: every engine runs in tts-serve
# ---------------------------------------------------------------------------
# OmniVoice, CosyVoice 3, Chatterbox, VoxCPM2 and Qwen3-TTS live in tts-serve, a
# separate service (the `tts` plugin, see docs/plugins.md) with its own API,
# its own worker lifecycle (on-demand start, keep-alive, eviction among its engines)
# and one provider folder per engine (manifest + adapter + worker + venv). Engine-
# specific request rules live in those adapters. This gateway forwards, keeps
# voices/ (presets, DEFAULT_TTS_VOICE), and stays the GPU owner: tts-serve asks
# POST /api/coordination/gpu-preflight before a cold start.
_TTS_STATUS_SEVERITY = ["error", "starting", "loading", "generating", "idle", "unloaded"]


def _named_engine(key: str, engines: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The engine with this id or alias; when it isn't installed, an installed one standing in for it (tts-serve's
    `stands_in_for`: chatterbox-mlx for chatterbox on a Mac, 2026-12-01) -- as tts-serve resolves it, so its
    `default_reference` is the one that counts. Rows without `installed` count as installed."""
    for e in engines:
        if key == e["id"] or key in (e.get("aliases") or []):
            if e.get("installed", True):
                return e
            return next((s for s in engines if s.get("installed", True) and e["id"] in (s.get("stands_in_for") or [])), e)
    return None


def _tts_serve_engine(name: str, view: Dict[str, Any]) -> Dict[str, Any]:
    e = _named_engine(name.strip().lower(), view.get("engines", []))
    if e is not None:
        return e
    known = ", ".join(e["id"] for e in view.get("engines", []))
    raise HTTPException(status_code=400, detail=f"Unknown TTS engine '{name}'. Use one of: {known}.")


@router.post(
    "/api/tts/generate",
    summary="Generate speech (engine-agnostic; the TTS plugin's default unless DEFAULT_TTS_ENGINE or `engine` says otherwise)",
)
async def generate_tts(req: TTSGenerateRequest, request: Request = None):
    """Unified TTS entry point. `engine` picks the backend; omit it for the server
    default (DEFAULT_TTS_ENGINE, else the TTS plugin's own). Every engine is served by
    tts-serve, started on demand; unavailable -> 503. A clone engine (tts-serve's
    default_reference) with no reference clip gets DEFAULT_TTS_VOICE and its .txt
    transcript."""
    view = await tts_client.engines() if await tts_client.ensure_running() else None
    if view is None:
        raise await tts_client.unavailable()
    name = (req.engine or DEFAULT_TTS_ENGINE or view.get("default_engine") or "").strip().lower()
    engine = _tts_serve_engine(name, view)

    ref_path, temp_path, ref_text = None, None, req.ref_text
    if req.voice:
        ref_path, synth_text = _synthetic_reference(req.voice, req.language, engine, _person(request))
        if req.ref_audio_base64 or req.ref_voice_path:
            raise HTTPException(status_code=400, detail="give either a voice or a reference clip, not both")
        ref_text = ref_text or synth_text
    else:
        ref_path, temp_path = _resolve_ref_audio(req)
    if not ref_path and engine.get("default_reference"):
        ref_path, default_txt = _default_ref_voice()
        if ref_text is None:
            ref_text = default_txt
    try:
        payload: Dict[str, Any] = {"engine": engine["id"], "text": req.text, "language": req.language,
                                   "response_format": "wav"}
        for key in ("variant", "instruct", "speaker"):
            value = getattr(req, key)
            if value:
                payload[key] = value
        if ref_text:
            payload["ref_text"] = ref_text
        if ref_path:
            payload["ref_audio_base64"] = _reference_b64(ref_path)
        params = dict(req.params or {})
        params.update({k: getattr(req, k) for k in ("temperature", "exaggeration", "cfg_weight")
                       if getattr(req, k) is not None})
        if params:
            payload["params"] = params
        # Only an explicit keep_alive is forwarded; otherwise the engine's own
        # default from its provider manifest applies (VoxCPM: 360 s, others 60 s).
        if "keep_alive" in req.model_fields_set and req.keep_alive is not None:
            payload["keep_alive"] = req.keep_alive
        wav = await tts_client.generate(payload)
    finally:
        for p_ in (temp_path,):
            if p_ and os.path.exists(p_):
                try:
                    os.remove(p_)
                except OSError:
                    pass
    if req.response_format == "binary":
        return Response(content=wav, media_type="audio/wav")
    return {"status": "success", "audio_base64": base64.b64encode(wav).decode("utf-8")}


async def tts_status_snapshot() -> Dict[str, Any]:
    """Engine-agnostic view of tts-serve's engines. `status` is the worst engine
    state (error > starting > loading > generating > idle > unloaded); 'unloaded'
    is fine -- engines lazy-load on the next call. Doesn't start tts-serve."""
    view = await tts_client.engines()
    engines = {e["id"]: {k: e.get(k) for k in ("status", "loaded", "variant", "device", "pid")}
               for e in (view or {}).get("engines", [])}
    agg = min((e["status"] for e in engines.values()),
              key=lambda s: _TTS_STATUS_SEVERITY.index(s) if s in _TTS_STATUS_SEVERITY else len(_TTS_STATUS_SEVERITY),
              default="unloaded")
    return {
        "status": agg,
        "ready": agg not in ("starting", "loading", "error"),
        "busy": agg in ("starting", "loading", "generating"),
        "default_engine": DEFAULT_TTS_ENGINE or (view or {}).get("default_engine"),
        "engines": engines,
        "tts_serve": {"available": view is not None, "plugin": getattr(tts_client.plugin(), "id", None)},
    }


@router.get("/api/tts/status", summary="Engine-agnostic TTS status (tts-serve's engines)")
async def get_tts_status():
    return await tts_status_snapshot()


@router.post("/api/tts/unload", summary="Unload OmniVoice (legacy path; same as /api/tts/omnivoice/unload)")
async def unload_tts(force: bool = False):
    return await tts_client.unload("omnivoice", force=force)


@router.post("/api/tts/{engine}/unload", summary="Unload a tts-serve engine (409 while busy)")
async def unload_tts_serve_engine(engine: str, force: bool = False):
    return await tts_client.unload(engine, force=force)


@router.post(
    "/api/tts/qwen3/generate",
    summary="DEPRECATED -- use POST /api/tts/generate with engine='qwen3'.",
    deprecated=True,
)
async def generate_qwen3_tts(req: Qwen3TTSGenerateRequest):
    fields = dict(text=req.text, engine="qwen3", variant=req.variant, language=req.language,
                  ref_audio_base64=req.ref_audio_base64, ref_voice_path=req.ref_voice_path, ref_text=req.ref_text,
                  instruct=req.instruct, speaker=req.speaker, response_format=req.response_format)
    if "keep_alive" in req.model_fields_set:
        fields["keep_alive"] = req.keep_alive
    return await generate_tts(TTSGenerateRequest(**fields))


# ---------------------------------------------------------------------------
# OpenAI audio compatibility
# ---------------------------------------------------------------------------

def _speech_params(req: "OpenAISpeechRequest") -> Dict[str, Any]:
    """The engine params a speech call names (`params`, plus `seed`), as TTSGenerateRequest takes them."""
    params = dict(req.params or {})
    if req.seed is not None:
        params["seed"] = req.seed
    return {"params": params} if params else {}


@router.post("/v1/audio/speech", summary="OpenAI-compatible speech generation")
async def openai_audio_speech(req: OpenAISpeechRequest, request: Request):
    from backend import synthetic_voices as sv
    from backend import voice_library as vl
    from backend.routers import gateway
    speech_model = gateway.speech_model_path(req.model)
    if speech_model:   # a speech-to-speech GGUF (LFM3-Omni): its own TTS, voice female|male (2026-11-03)
        return await gateway.model_speech(speech_model, req.input, req.language, req.voice, req.seed,
                                          stream=bool(req.stream))
    if sv.is_synthetic(req.voice) or vl.is_own(req.voice):   # a synthetic or own voice: cloned, nothing else matched
        engine = await _speech_engine(req.model)
        eng = (engine or DEFAULT_TTS_ENGINE or "").strip().lower()
        variant = {"cosyvoice": "zero_shot", "cosy": "zero_shot", "cosyvoice3": "zero_shot", "qwen3": "base"}.get(eng)
        return await generate_tts(TTSGenerateRequest(
            text=req.input, language=(req.language or "en"), engine=engine, variant=variant, voice=req.voice,
            response_format="binary", **_speech_params(req)), request)
    ref_voice_path = None
    instruct = None
    if os.path.exists(_VOICES_DIR) and req.voice:
        # Audio files only (the .txt transcript sidecars share the stem and used to win
        # whenever listdir() returned them first -> "Format not recognised" 500s); an
        # exact stem/filename match beats a mere prefix match.
        want = req.voice.lower()
        audio = sorted(f for f in os.listdir(_VOICES_DIR)
                       if os.path.splitext(f)[1].lower() in (".wav", ".mp3", ".flac", ".ogg"))
        exact = [f for f in audio if f.lower() == want or os.path.splitext(f)[0].lower() == want]
        prefix = [f for f in audio if f.lower().startswith(want)]
        if exact or prefix:
            ref_voice_path = os.path.join(_VOICES_DIR, (exact or prefix)[0])
    # OpenAI's 6 built-in voice names carry no meaning here -- treat them as "no voice
    # given" rather than as a style instruction / preset name.
    _OPENAI_VOICES = {"alloy", "echo", "fable", "onyx", "nova", "shimmer", "ash", "coral", "sage"}
    if not ref_voice_path and req.voice and req.voice.strip().lower() not in _OPENAI_VOICES:
        instruct = req.voice
    # OpenAI's `model` field selects the engine: an engine id or alias (exactly, or contained in it -- "qwen-tts",
    # "chatterbox-mlx" ...); anything else (incl. "tts-1") uses the server default.
    engine = await _speech_engine(req.model)
    eng = (engine or "").strip().lower()
    variant = None
    ref_text = None
    speaker, speaker_mode = await _engine_speaker(engine, req.voice)
    if speaker:   # `voice` names one of the engine's own speakers (Piper's voices, Qwen3's presets ...)
        ref_voice_path, instruct, variant = None, None, speaker_mode
    if ref_voice_path:
        # Transcript from the preset's .txt sidecar, for every engine: CosyVoice
        # zero_shot and Qwen3 base REQUIRE it (Qwen3 400s without), OmniVoice uses
        # it instead of auto-transcribing, Chatterbox ignores it.
        _t = os.path.splitext(ref_voice_path)[0] + ".txt"
        ref_text = open(_t, encoding="utf-8").read().strip() if os.path.isfile(_t) else None
    if eng in ("cosyvoice", "cosy", "cosyvoice3"):
        # A `voice` that matched a preset -> clone it (zero_shot, transcript from its
        # .txt sidecar). A free-form `voice` -> that's a style description: instruct2
        # on the default reference. Nothing -> zero_shot on the default reference.
        if ref_voice_path:
            variant = "zero_shot"
        else:
            variant = "instruct" if instruct else "zero_shot"
    elif eng == "qwen3" and instruct:
        # A bare `voice` description -> Qwen3's VoiceDesign checkpoint (free-form),
        # not the reference-clone default.
        variant = "voice_design"
    tts_req = TTSGenerateRequest(
        text=req.input, language=(req.language or "en"), engine=engine, variant=variant,
        ref_voice_path=ref_voice_path, ref_text=ref_text if not speaker else None, instruct=instruct,
        speaker=speaker, response_format="binary", **_speech_params(req),
    )
    return await generate_tts(tts_req)


# the header an app names the person with when it serves several people; None (the default): every voice is the
# owner's. An installation's own additions may set it.
PERSON_HEADER: Optional[str] = None


def _person(request: Optional[Request]) -> str:
    """Who a voice belongs to: the person an app names (PERSON_HEADER), else the owner -- like every other call
    from this machine. Another account on this machine the owner named (AI_SERVE_LOCAL_ACCOUNTS) is "local:<name>",
    whatever header it sends."""
    own = getattr(getattr(request, "state", None), "person", None) if request is not None else None
    if own:
        return own
    raw = (request.headers.get(PERSON_HEADER) or "").strip() if request is not None and PERSON_HEADER else ""
    if raw and len(raw) <= 128 and raw.isprintable():
        return raw
    return os.environ.get("LLAMA_SERVE_OWNER_SUB") or "owner"


def _synthetic_reference(voice: str, language: Optional[str], engine: Dict[str, Any],
                         person: Optional[str] = None) -> tuple:
    """`synthetic:<id>` or the person's own `my:<id>` -> (clip, transcript) for an engine that takes a reference."""
    from backend import synthetic_voices as sv
    from backend import voice_library as vl
    if not (sv.is_synthetic(voice) or vl.is_own(voice)):
        raise HTTPException(status_code=400, detail="voice: synthetic:<id> or one of your own (my:<id>), "
                                                    "GET /v1/audio/voices")
    modes = engine.get("modes") or []
    if modes and not any((m.get("inputs") or {}).get("reference") in ("optional", "required") for m in modes):
        raise HTTPException(status_code=400, detail=f"{engine.get('name') or engine['id']} takes no reference voice "
                                                    f"-- use one of its own voices (speakers)")
    try:
        if vl.is_own(voice):
            return vl.resolve(VOICE_LIBRARY_DIR, person or _person(None), voice)
        voices, _ = sv.load(_VOICES_DIR, SYNTHETIC_VOICES_FILE)
        return sv.resolve(voices, voice, language)
    except (sv.SyntheticVoiceError, vl.VoiceLibraryError) as e:
        raise HTTPException(status_code=400, detail=str(e))


# --------------------------------------------------------------------------- each person's own voices

def _decode_clip(raw: bytes) -> bytes:
    """An uploaded clip -> loudness-normalised 24 kHz mono WAV, 3-30 s; else 400."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in"), os.path.join(d, "out.wav")
        with open(src, "wb") as f:
            f.write(raw)
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-af",
                                "loudnorm=I=-18:TP=-1.5:LRA=11", "-ar", "24000", "-ac", "1", out],
                               capture_output=True, timeout=120)
        except FileNotFoundError:
            from backend.ffmpeg_tool import MISSING
            raise HTTPException(status_code=503, detail=MISSING)
        if r.returncode != 0 or not os.path.isfile(out):
            raise HTTPException(status_code=400, detail="that file is not audio ffmpeg can read")
        # the length from the WAV ffmpeg wrote: the bundled ffmpeg (backend/ffmpeg_tool.py) comes without ffprobe
        import wave
        try:
            with wave.open(out, "rb") as w:
                seconds = w.getnframes() / float(w.getframerate())
        except (wave.Error, EOFError, ZeroDivisionError):
            raise HTTPException(status_code=400, detail="that file is not audio ffmpeg can read")
        if not 3.0 <= seconds <= 30.0:
            raise HTTPException(status_code=400, detail=f"a voice clip must be 3-30 seconds (this one: {seconds:.1f} s)")
        with open(out, "rb") as f:
            return f.read()


async def _transcribe_clip(wav: bytes, language: Optional[str]) -> str:
    """The clip's transcript by Whisper (the cloning engines need one); '' if speech recognition is unavailable."""
    try:
        result = await transcribe_stt(STTTranscribeRequest(audio_base64=base64.b64encode(wav).decode(),
                                                           language=language or None))
        return (result.get("plain_transcript") or result.get("transcript") or "").strip()
    except Exception as e:
        logger.warning(f"voice upload: no transcript ({e})")
        return ""


@router.get("/v1/audio/voices", summary="The voices the caller may speak with: the synthetic ones and their own")
async def list_audio_voices(request: Request):
    from backend import synthetic_voices as sv
    from backend import voice_library as vl
    synth, _ = sv.load(_VOICES_DIR, SYNTHETIC_VOICES_FILE)
    return {"voices": [dict(v, own=False) for v in sv.catalog_entries(synth)]
                      + vl.list_voices(VOICE_LIBRARY_DIR, _person(request))}


@router.post("/v1/audio/voices", status_code=201, summary="Add a voice of your own (a 3-30 s clip of your voice)")
async def add_audio_voice(request: Request, file: UploadFile = File(...), label: str = Form(""),
                          consent: str = Form(...), transcript: Optional[str] = Form(None),
                          language: Optional[str] = Form(None)):
    from backend import voice_library as vl
    if consent.strip().lower() != "true":
        raise HTTPException(status_code=400, detail="consent=true: it is your own voice, or you have permission")
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="a voice clip may be 15 MB at most")
    wav = _decode_clip(raw)
    text = (transcript or "").strip()[:1000] or await _transcribe_clip(wav, language)
    try:
        return vl.add_voice(VOICE_LIBRARY_DIR, _person(request), wav, label, text, (language or None))
    except vl.VoiceLibraryError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/v1/audio/voices/{voice_id}", status_code=204, summary="Delete one of your own voices")
async def delete_audio_voice(voice_id: str, request: Request):
    from backend import voice_library as vl
    try:
        vl.delete_voice(VOICE_LIBRARY_DIR, _person(request), voice_id)
    except vl.VoiceLibraryError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return Response(status_code=204)


async def _engine_speaker(engine: Optional[str], voice: Optional[str]):
    """(speaker, mode variant) when `voice` is one of the engine's own speakers per its catalog, else (None, None)."""
    if not voice:
        return None, None
    view = await tts_client.engines() if await tts_client.ensure_running() else None
    name = (engine or DEFAULT_TTS_ENGINE or (view or {}).get("default_engine") or "").strip().lower()
    want = voice.strip().lower()
    e = _named_engine(name, (view or {}).get("engines", []))
    if e is not None:
        for m in e.get("modes") or []:
            for sp in m.get("speakers") or []:
                if isinstance(sp, str) and sp.lower() == want:
                    return sp, m.get("variant")
    return None, None


async def _transcription_engine(model: Optional[str]) -> Optional[str]:
    """/v1/audio/transcriptions' `model` -> an engine id of the transcription plugins, or None (= the default; e.g.
    OpenAI's "whisper-1"). Exact id/alias first, then the first engine whose id or alias the name contains
    ("moss-transcribe" -> moss)."""
    ml = (model or "").strip().lower()
    view = await stt_client.engines() if ml and await stt_client.ensure_running() else None
    engines = (view or {}).get("engines", [])
    for e in engines:
        if ml == e["id"] or ml in (e.get("aliases") or []):
            return e["id"]
    for e in engines:
        if any(n and n in ml for n in [e["id"], *(e.get("aliases") or [])]):
            return e["id"]
    return None


async def _speech_engine(model: Optional[str]) -> Optional[str]:
    """/v1/audio/speech's `model` -> an engine id of the TTS plugin, or None (= its default). Exact id/alias first,
    then the first engine whose id or alias the name contains (e.g. "qwen-tts" -> qwen3 via alias "qwen")."""
    ml = (model or "").strip().lower()
    if not ml:
        return DEFAULT_TTS_ENGINE or None
    view = await tts_client.engines() if await tts_client.ensure_running() else None
    engines = (view or {}).get("engines", [])
    exact = _named_engine(ml, engines)
    if exact is not None:
        return exact["id"]
    for e in engines:
        if any(n and n in ml for n in [e["id"], *(e.get("aliases") or [])]):
            return e["id"]
    return DEFAULT_TTS_ENGINE or None


def _subtitle_ts(seconds: float, sep: str) -> str:
    ms = int(round(max(seconds, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def openai_transcription_response(result: Dict[str, Any], response_format: str,
                                  language: Optional[str]):
    """transcribe_stt()'s result in OpenAI's response_format shapes: json (default),
    text, verbose_json, srt, vtt. Some OpenAI clients ask for verbose_json
    by default and returns the raw body for srt/vtt."""
    fmt = (response_format or "json").lower()
    text = result["transcript"]
    segments = result.get("segments") or []
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt in ("srt", "vtt"):
        sep = "," if fmt == "srt" else "."
        blocks = []
        for i, seg in enumerate(segments, 1):
            span = f"{_subtitle_ts(seg['start'], sep)} --> {_subtitle_ts(seg['end'], sep)}"
            blocks.append(f"{i}\n{span}\n{seg['text'].strip()}" if fmt == "srt"
                          else f"{span}\n{seg['text'].strip()}")
        body = "\n\n".join(blocks) + "\n"
        if fmt == "vtt":
            body = "WEBVTT\n\n" + body
        return PlainTextResponse(body, media_type="text/vtt" if fmt == "vtt" else "text/plain")
    if fmt == "verbose_json":
        out: Dict[str, Any] = {
            "task": "transcribe",
            "text": text,
            "segments": [{"id": i, "start": s["start"], "end": s["end"], "text": s["text"]}
                         for i, s in enumerate(segments)],
        }
        if language:
            out["language"] = language
        if result.get("duration_s") is not None:
            out["duration"] = result["duration_s"]
        return out
    if fmt != "json":
        raise HTTPException(status_code=400, detail=f"Unsupported response_format '{response_format}' "
                            "(json, text, verbose_json, srt, vtt)")
    return {"text": text}


@router.post("/v1/audio/transcriptions", summary="OpenAI-compatible transcription")
async def openai_audio_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    response_format: str = Form("json"),
    keep_alive: Optional[int] = Form(None),   # extension: seconds Whisper stays loaded afterwards (default 300)
):
    """Same transcription as POST /api/stt/transcribe, wrapped in the OpenAI
    multipart-upload shape. `model` picks a transcription engine by id or alias (e.g. `moss-transcribe` ->
    moss); anything else (OpenAI's `whisper-1`) uses the default. `file` accepts video too, not just audio -- delegates to
    transcribe_stt(), whose ffmpeg-backed decoding content-sniffs regardless of container.
    `language` is forwarded (auto-detect is known-unreliable, see CLAUDE.md's STT notes).
    """
    if keep_alive is not None and not 1 <= keep_alive <= 86400:
        raise HTTPException(status_code=400, detail="keep_alive: 1 .. 86400 seconds")
    content = await file.read()
    audio_base64 = base64.b64encode(content).decode("utf-8")
    engine = await _transcription_engine(model)
    stt_req = STTTranscribeRequest(audio_base64=audio_base64, language=language or None, engine=engine,
                                   **({"keep_alive": keep_alive} if keep_alive is not None else {}))
    result = await transcribe_stt(stt_req)
    return openai_transcription_response(result, response_format, language)


# ---------------------------------------------------------------------------
# ComfyUI management
# ---------------------------------------------------------------------------

@router.get("/v1/audio/models", summary="Speech engines (text-to-speech and transcription) with their modes and options; "
                                     "with ?task=music|sound|all the music / sound effect models")
async def openai_audio_models(task: Optional[str] = None):
    """What tts-serve and stt-serve offer, as they describe it themselves (backend/audio_catalog.py).
    Starts either service if needed; one that stays down is reported with a reason. With `task`: the models of the
    `audio` plugins (music, sound effects -- backend/routers/audio_jobs.py)."""
    if task is not None:
        from backend.routers.audio_jobs import generator_models
        return await generator_models(task)
    from backend.audio_catalog import audio_catalog
    tts_view = await tts_client.engines() if await tts_client.ensure_running() else None
    stt_view = None
    if await stt_client.ensure_running():
        try:
            stt_view = await stt_client.call("catalog")
        except HTTPException:
            stt_view = None
    from backend import synthetic_voices as sv
    voices, _ = sv.load(_VOICES_DIR, SYNTHETIC_VOICES_FILE)
    return audio_catalog(tts_view, stt_view, default_voice=DEFAULT_TTS_VOICE,
                         synthetic_voices=sv.catalog_entries(voices), default_engine=DEFAULT_TTS_ENGINE or "")


@router.get("/v1/images/models", summary="Image models from the image plugins (ComfyUI, MOSS, Iris ...) for apps to pick from")
async def image_models(task: str = "generate"):
    """task: generate (default) | edit | style | remove_background | upscale | all. Every image model comes from an
    image plugin (backend/plugins/images.py); `default` is the plugin's suggestion for that task."""
    from backend.plugins import images as image_plugins
    if task not in ("generate", "edit", "style", "remove_background", "upscale", "all"):
        raise HTTPException(status_code=400, detail="task: generate | edit | style | remove_background | upscale | all")
    entries, errors = await image_plugins.catalog()
    rows = [image_plugins.row(e) for e in entries if task == "all" or task in e["tasks"]]
    default = next((r["id"] for r in rows if r.get("default") and r.get("available")), rows[0]["id"] if rows else None)
    out = {"object": "list", "default": default, "data": rows}
    if errors:
        out["errors"] = errors
    return out


def _plugin_answer(r) -> Dict[str, Any]:
    """An image plugin's answer: its JSON on success, its status and message otherwise."""
    try:
        data = r.json()
    except ValueError:
        data = {"detail": r.text[:500]}
    if r.status_code >= 400:
        detail = data.get("detail") if isinstance(data, dict) else None
        raise HTTPException(status_code=r.status_code if r.status_code in (400, 404, 409, 422, 429, 503, 507) else 502,
                            detail=detail if isinstance(detail, str) else f"image plugin answered {r.status_code}")
    return data


# names OpenAI clients send without knowing our models -- they get the default model for the task
_OPENAI_IMAGE_NAMES = frozenset({"default", "auto", "dall-e-2", "dall-e-3", "gpt-image-1", "gpt-image-1-mini",
                                 "gpt-image-1.5", "gpt-image-2"})


def _with_model(answer: Any, entry: Dict[str, Any]) -> Any:
    """Which model made the picture (2026-10-30, Novel-App: an answer must say it -- a name the gateway didn't know
    gets the default model, as OpenAI clients expect)."""
    if isinstance(answer, dict):
        answer.setdefault("model", entry["id"])
    return answer


async def _image_target(model: Optional[str], task: str):
    """(plugin, entry) for `model`; a missing name or one of OpenAI's (dall-e-3 ...) gets the default model for
    `task`; any other unknown name is refused (400, or 503 while an image plugin doesn't answer)."""
    from backend.plugins import images as image_plugins
    found = await image_plugins.find(model)
    if found is not None:
        if task not in found[1]["tasks"]:
            verb = "edits images; use /v1/images/edits" if task == "generate" else f"can't do {task}"
            raise HTTPException(status_code=400, detail=f"{found[1]['label']} {verb}")
        return found
    entries, errors = await image_plugins.catalog()
    if model and model.strip().lower() not in _OPENAI_IMAGE_NAMES:
        # Only OpenAI's own names (and "default") mean "the default model". 2026-10-30, Novel-App: image-serve's
        # manifest was refused for a while, so z-image-turbo and moss-* were unknown -- and silently became Iris,
        # byte for byte the same picture for both. A name we don't know is an error now: 503 while some image
        # plugin doesn't answer (it may be the one listing it), else 400.
        known = ", ".join(sorted(e["id"] for e in entries if task in e["tasks"])) or "none"
        if errors:
            raise HTTPException(status_code=503, detail=f"image model {model!r} not found while not every image "
                                                        f"plugin answers ({'; '.join(errors)[:300]}) -- try again soon")
        raise HTTPException(status_code=400, detail=f"unknown image model {model!r} for {task} (known: {known})")
    usable = [e for e in entries if task in e["tasks"] and e.get("available")]
    entry = next((e for e in usable if e.get("default")), usable[0] if usable else None)
    if entry is None:
        raise HTTPException(status_code=503, detail="No image plugin is set up or running (see Apps & Services).")
    return await image_plugins.find(entry["id"])


def _lora_check(entry: Dict[str, Any], loras) -> None:
    """A model whose row doesn't say `loras: true` gets none -- refused here, before the plugin queues anything."""
    if loras and not entry.get("loras"):
        raise HTTPException(status_code=400, detail=f"{entry['label']} takes no LoRAs (see GET /v1/images/models: "
                                                    f"rows with loras: true)")


def _form_loras(raw: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """`loras` of a multipart edit: the JSON text of the list generations take."""
    if raw is None:
        return None
    from pydantic import TypeAdapter, ValidationError
    try:
        items = TypeAdapter(List[ImageLora]).validate_json(raw)
    except ValidationError:
        raise HTTPException(status_code=400, detail="loras: JSON, a list of {name, strength -2..2}")
    if len(items) > MAX_IMAGE_LORAS:
        raise HTTPException(status_code=400, detail=f"at most {MAX_IMAGE_LORAS} LoRAs")
    return [i.model_dump() for i in items]


@router.get("/v1/images/loras", summary="LoRAs the image plugins offer (extension), each with the models it fits")
async def image_loras(model: Optional[str] = None):
    """Rows {name, provider, models?, base_model?, description?, trigger_words?, recommended_strength?}; `models` =
    the catalog ids it was made for ([] = not known). `model` = only those made for it ([] for a model that takes
    none)."""
    from backend.plugins import images as image_plugins
    from backend.plugins import registry
    if model is not None:
        found = await image_plugins.find(model)
        if found is None:
            raise HTTPException(status_code=400, detail=f"unknown image model {model!r}")
        p, entry = found
        if not entry.get("loras"):
            return {"object": "list", "data": []}
        try:
            return {"object": "list", "data": await image_plugins.loras(p, entry["id"])}
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    rows, errors = [], []
    for p in registry.providers("image"):
        try:
            rows += await image_plugins.loras(p)
        except RuntimeError as e:
            errors.append(str(e))
    out = {"object": "list", "data": rows}
    if errors:
        out["errors"] = errors
    return out


@router.post("/v1/images/generations", summary="OpenAI-compatible image generation (routed to the image plugin of the model)")
async def openai_image_generation(req: ImageGenerationRequest, x_request_id: Optional[str] = Header(None)):
    from backend.plugins import images as image_plugins
    rid = x_request_id if x_request_id and re.fullmatch(r"[A-Za-z0-9_-]{16,64}", x_request_id) else None
    p, entry = await _image_target(req.model, "generate")
    _lora_check(entry, req.loras)
    # only what the caller sent: the schema's defaults (size 1024x1024, response_format url) aren't theirs
    body = {**req.model_dump(exclude_unset=True, exclude_none=True), "model": entry["id"]}
    try:
        r = await image_plugins.forward(p, "generate", request_id=rid, json=body)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return _with_model(_plugin_answer(r), entry)


class ImageCancelRequest(BaseModel):
    request_id: str


@router.post("/v1/images/cancel", summary="Stop one running image generation (the one sent with this X-Request-Id)")
async def cancel_image_generation(req: ImageCancelRequest):
    from backend.plugins import images as image_plugins
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", req.request_id or ""):
        raise HTTPException(status_code=400, detail="request_id: 16-64 of A-Z, a-z, 0-9, _ and -")
    return {"cancelled": await image_plugins.cancel(req.request_id)}


class ImageUpscaleRequest(BaseModel):
    image: str                       # the picture: base64, or a data: URL
    scale: Literal[2, 4] = 2
    model: Optional[str] = None      # an upscale model from /v1/images/models?task=upscale; none = its default


@router.post("/v1/images/upscale", summary="Enlarge a picture 2x or 4x (extension; the image plugin's upscale models)")
async def image_upscale(req: ImageUpscaleRequest, x_request_id: Optional[str] = Header(None)):
    """JSON in, OpenAI's image answer out ({data: [{b64_json}], model}). The same as /v1/images/edits with
    task=upscale -- this shape is for callers that hold the picture as base64 already."""
    raw = req.image.split(",", 1)[1] if req.image.startswith("data:") else req.image
    try:
        data = base64.b64decode(raw, validate=True)
    except ValueError:
        raise HTTPException(status_code=400, detail="image: base64 or a data: URL")
    if not data:
        raise HTTPException(status_code=400, detail="image is empty")
    return await _image_edit(req.model, "upscale", [("image.png", data, "application/octet-stream")], scale=req.scale,
                             x_request_id=x_request_id)


@router.post("/v1/images/edits", summary="OpenAI-compatible image editing (routed to the image plugin of the model)")
async def openai_image_edit(
    # one or more images (`image` repeated, or OpenAI's `image[]`), in prompt order: "picture 1", "picture 2" ...;
    # how many a model takes = its catalog row's max_images (Qwen-Image-Edit 2511: a background + up to four figures)
    image: Optional[List[UploadFile]] = File(None),
    image_list: Optional[List[UploadFile]] = File(None, alias="image[]"),
    prompt: Optional[str] = Form(None),  # required for edit and style
    model: Optional[str] = Form(None),
    seed: Optional[int] = Form(None),   # extension: same seed + image + prompt = same result (Figure-Workshop)
    # extension: edit | style (style: `reference` = the style image) | remove_background (no prompt; the image back
    # as a PNG with alpha -- cut-out figures) | upscale (no prompt; `scale` 2 or 4, the plugin's default otherwise)
    task: str = Form("edit"),
    reference: Optional[UploadFile] = File(None),
    aspect_ratio: Optional[str] = Form(None),   # extension: the output's shape (else the first image's)
    scale: Optional[int] = Form(None),          # extension, task=upscale only
    # extension: JSON text of [{name, strength}] (GET /v1/images/loras), for edit/style models with loras: true
    loras: Optional[str] = Form(None),
    x_request_id: Optional[str] = Header(None),
):
    if seed is not None and not 0 <= seed < 2 ** 50:
        raise HTTPException(status_code=400, detail="seed must be 0 .. 2^50")
    if task not in ("edit", "style", "remove_background", "upscale"):
        raise HTTPException(status_code=400, detail="task: edit | style | remove_background | upscale")
    if task not in ("remove_background", "upscale") and not prompt:
        raise HTTPException(status_code=400, detail=f"{task} needs a prompt")
    if image and image_list:
        raise HTTPException(status_code=400, detail="send the images either as image or as image[], not both")
    images = image or image_list or []
    if not images:
        raise HTTPException(status_code=400, detail="an edit needs an image")
    uploads = [(i.filename or "image.png", await i.read(), i.content_type or "application/octet-stream") for i in images]
    ref = None if reference is None else (reference.filename or "reference.png", await reference.read(),
                                          reference.content_type or "application/octet-stream")
    return await _image_edit(model, task, uploads, prompt=prompt, seed=seed, aspect_ratio=aspect_ratio, scale=scale,
                             reference=ref, loras=_form_loras(loras), x_request_id=x_request_id)


async def _image_edit(model, task, uploads, prompt=None, seed=None, aspect_ratio=None, scale=None, reference=None,
                      loras=None, x_request_id=None):
    """Checks against the model's catalog row, then the plugin listing it does the work. `uploads`: (filename,
    bytes, content type) per image."""
    from backend.plugins import images as image_plugins
    if scale is not None and (task != "upscale" or scale not in (2, 4)):
        raise HTTPException(status_code=400, detail="scale: 2 or 4, with task=upscale")
    images = uploads
    p, entry = await _image_target(model, task)
    _lora_check(entry, loras)
    top = entry.get("max_images") or 1
    if len(images) > top:
        raise HTTPException(status_code=400, detail=f"{entry['label']} takes at most {top} image{'s' if top > 1 else ''}")
    if aspect_ratio is not None and aspect_ratio not in entry.get("aspect_ratios", []):
        raise HTTPException(status_code=400, detail=f"{entry['label']} supports the aspect ratios "
                                                    f"{', '.join(entry.get('aspect_ratios', [])) or '(none)'}")
    fields = {"model": entry["id"], "task": task, **({"prompt": prompt} if prompt else {}),
              **({"seed": str(seed)} if seed is not None else {}),
              **({"aspect_ratio": aspect_ratio} if aspect_ratio else {}),
              **({"scale": str(scale)} if scale is not None else {}),
              **({"loras": json.dumps(loras)} if loras else {})}
    files = [("image", u) for u in images]
    if reference is not None:
        files.append(("reference", reference))
    rid = x_request_id if x_request_id and re.fullmatch(r"[A-Za-z0-9_-]{16,64}", x_request_id) else None
    try:
        r = await image_plugins.forward(p, "edit", request_id=rid, data=fields, files=files)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return _with_model(_plugin_answer(r), entry)
