"""Plugin contracts -- pure rules (no I/O). Spec for plugin authors: docs/plugins.md. Tests:
tests/unit/test_plugin_contracts.py.

Optional capabilities come from apps that declare `provides` in their llama-serve.service.json instead of being
built into the gateway (owner, 2026-10-21: "es sollte tatsächlich nichts davon hardcoded sein, sondern alles
pluginable"). The gateway's core keeps llama.cpp, the GPU manager, the catalogs, access rules and Apps & Services.
The owner chose the capability list the same day (incl. video, audio, documents, translation, moderation, 3D,
agent tools via MCP and realtime speech) so later plugins don't each invent their own interface.

Threat model: a plugin is an app under SERVICE_ROOTS -- trusted like any app there (whoever can put a manifest
there could already edit that app). What a plugin *returns* is not trusted: catalog entries and job status are
checked field by field, unknown fields dropped, ids can't clash with another plugin's (first owner keeps them), a
broken plugin yields errors, not a broken catalog, and result files are only ever paths on the plugin itself. The
gateway only calls `http://127.0.0.1:<manifest port><declared path>`: no hosts, schemes, queries, `..` or control
characters in paths -- a manifest can't point the gateway elsewhere. Agent tools carry a `risk`; without one they
count as the riskiest kind (execute).

Vocabulary:
- capability  llm | image | video | audio | tts | stt | documents | translate | moderation | model3d | tools |
              realtime | access | advice
- endpoint    a named path of the plugin for one part of a capability (catalog, generate, jobs, ...)
- jobs        the one pattern for long work: POST {jobs} -> 202 {id}; GET {jobs}/{id} -> status; POST
              {jobs}/{id}/cancel; result files under the plugin's own paths
- gpu         none | shared (asks the GPU manager before loading) | exclusive (owns all GPUs while it runs)
- catalog     the plugin's answer to "what can you do?" -- entries with an `id` the gateway routes requests by,
              each with `license` and `commercial_use`
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


# capability -> required / optional endpoints, the catalog's list key, and whether it may use a GPU
CAPABILITIES: Dict[str, Dict[str, Any]] = {
    # an OpenAI-compatible server (MLX, vLLM, Ollama, Strata ...): {openai}/models, /chat/completions,
    # /embeddings, /rerank; optional sparse embeddings (lexical weights, e.g. bge-m3's) and `load` (POST {"model"}:
    # load now and answer once it serves -- for a server that takes minutes to load)
    "llm": {"required": ("openai",), "optional": ("sparse", "load"), "list": "data"},
    # comfyui_api: a path prefix the gateway forwards /api/comfyui/* to (compatibility with apps that use ComfyUI's
    # job API from before image plugins existed)
    "image": {"required": ("catalog", "generate"), "optional": ("edit", "cancel", "jobs", "comfyui_api", "loras"),
              "list": "data"},
    "video": {"required": ("catalog", "jobs"), "optional": (), "list": "data"},
    "audio": {"required": ("catalog", "jobs"), "optional": (), "list": "data"},          # music, sound effects
    "tts": {"required": ("catalog", "generate"), "optional": ("status", "jobs"), "list": "engines"},
    "stt": {"required": ("catalog", "transcribe"), "optional": ("status", "live", "jobs"), "list": "engines"},
    "documents": {"required": ("catalog", "jobs"), "optional": (), "list": "data"},      # OCR / extraction
    "translate": {"required": ("catalog", "translate"), "optional": (), "list": "data"},
    "moderation": {"required": ("catalog", "moderate"), "optional": (), "list": "data"},  # OpenAI moderations shape
    "model3d": {"required": ("catalog", "jobs"), "optional": (), "list": "data"},
    # image analysis: faces (boxes, landmarks, embeddings), objects; `analyze` takes images + the tasks wanted
    "vision": {"required": ("catalog", "analyze"), "optional": (), "list": "data"},
    # agent tools: an MCP server (streamable HTTP); its tools/list result is the catalog. Optional `files`: GET
    # {files}/<id> serves a file a tool downloaded (2026-12-11, ai-serve-web's fetch_file) -- results carry text only
    "tools": {"required": ("mcp",), "optional": ("files",), "list": "tools", "no_gpu": True},
    # realtime speech conversation over a WebSocket (OpenAI-Realtime-like)
    "realtime": {"required": ("catalog", "realtime"), "optional": (), "list": "data"},
    # a personal assistant for apps (2026-12-10, first plugin: ai-serve-assistant): `jobs` takes a goal in words
    # (+ files) and answers with the job contract below -- result.text (its answer), result.files, result.data
    "assistant": {"required": ("jobs",), "optional": (), "list": "data", "no_gpu": True},
    # model advice (2026-10-25, first plugin: model-bench): which language models suit a domain under speed / memory
    # limits, from measurements; catalog = the domains it can rank for, `recommend` ranks (normalize_recommendation)
    "advice": {"required": ("catalog", "recommend"), "optional": (), "list": "data", "no_gpu": True},
    # text recognition on the CPU (2026-12-12, first plugin: ai-serve-ocr = RapidOCR): `recognize` takes
    # {"images_base64": [...]} (page images; ai-serve renders PDFs first) and answers {"pages": [{"text", "lines"?}]},
    # one per image in order. /api/ocr uses it for plain text without a GPU or when asked (backend/plugins/ocr.py)
    "ocr": {"required": ("catalog", "recognize"), "optional": (), "list": "data", "no_gpu": True},
}
GPU_MODES = ("none", "shared", "exclusive")
# every capability may have these: status (what it holds, which processes), release (free idle GPU memory), logs,
# install (GET: what it can download -- models, engines; POST {"id"}: start one; the plugin picks the files and
# checks them -- normalize_install). GPU plugins must: shared -> status + release, exclusive -> status.
COMMON_ENDPOINTS = ("status", "release", "logs", "install", "notices")   # notices: backend/notice_rules.py
INSTALL_STATES = ("missing", "downloading", "installed", "failed")
MAX_ENTRIES = 500
MAX_LIMIT_ADVICE = 100
JOB_STATUSES = ("queued", "running", "done", "failed", "cancelled")

_PATH = re.compile(r"^/[A-Za-z0-9._~/-]{0,200}$")
_ENTRY_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
# language model names as servers really use them: Ollama `name:tag`, LM Studio `publisher/model`, hf.co/... paths
_LLM_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}$")
_TOOL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOKEN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_ASPECT = re.compile(r"^\d{1,2}:\d{1,2}$")
_SIZE = re.compile(r"^\d{2,5}x\d{2,5}$")
_LANG = re.compile(r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$")
_MIME = re.compile(r"^[a-z]+/[a-z0-9.+-]{1,60}$")
_FILE = re.compile(r"^[A-Za-z0-9._ -]{1,128}$")


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Provision:
    capability: str
    endpoints: Mapping[str, str]
    gpu: str = "none"


def _path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _PATH.match(value) or "//" in value or "/../" in value + "/" \
            or value.endswith("/..") or "/./" in value + "/":
        raise ContractError(f"{where}: a plain path starting with / (no host, query, '..' or '//')")
    return value


def parse_provides(raw: Any) -> Dict[str, Provision]:
    """The `provides` block of a service manifest."""
    if not isinstance(raw, dict) or not raw:
        raise ContractError("provides is an object: {capability: {endpoint: path, gpu?}}")
    out = {}
    for cap, decl in raw.items():
        spec = CAPABILITIES.get(cap)
        if spec is None:
            hint = " (renamed to llm)" if cap == "chat" else ""
            raise ContractError(f"unknown capability {cap!r}{hint} (known: {', '.join(CAPABILITIES)})")
        if not isinstance(decl, dict):
            raise ContractError(f"provides.{cap} must be an object")
        known = set(spec["required"]) | set(spec["optional"]) | set(COMMON_ENDPOINTS) | {"gpu"}
        unknown = sorted(set(decl) - known)
        if unknown:
            raise ContractError(f"provides.{cap}: unknown {', '.join(unknown)} (known: {', '.join(sorted(known))})")
        missing = [e for e in spec["required"] if e not in decl]
        if missing:
            raise ContractError(f"provides.{cap}: missing {', '.join(missing)}")
        gpu = decl.get("gpu", "none")
        if gpu not in GPU_MODES:
            raise ContractError(f"provides.{cap}.gpu: one of {', '.join(GPU_MODES)}")
        if spec.get("no_gpu") and gpu != "none":
            raise ContractError(f"provides.{cap}: never takes a GPU of its own")
        needed = {"shared": ("status", "release"), "exclusive": ("status",)}.get(gpu, ())
        lacking = [e for e in needed if e not in decl]
        if lacking:
            raise ContractError(f"provides.{cap}: gpu {gpu} needs {', '.join(lacking)} (the GPU manager asks it "
                                f"what it holds and how to free it)")
        endpoints = {k: _path(v, f"provides.{cap}.{k}") for k, v in decl.items() if k != "gpu"}
        if cap == "llm" and not endpoints["openai"].endswith("/v1"):
            raise ContractError("provides.llm.openai: the path of the OpenAI-compatible API, ending in /v1")
        out[cap] = Provision(cap, endpoints, gpu)
    return out


def plugin_url(port: int, provision: Provision, endpoint: str, suffix: str = "") -> str:
    """The only URL shape the gateway calls a plugin at (`suffix`: e.g. "/<job id>" under {jobs})."""
    if endpoint not in provision.endpoints:
        raise ContractError(f"{provision.capability}: no {endpoint!r} endpoint declared")
    if not isinstance(port, int) or not 1024 <= port <= 65535:
        raise ContractError("plugin port must be 1024-65535")
    if suffix:
        _path(suffix, "suffix")
    return f"http://127.0.0.1:{port}{provision.endpoints[endpoint]}{suffix}"


# ------------------------------------------------------------------ untrusted answers: small helpers

def _text(v: Any, limit: int, default: str = "") -> str:
    if not isinstance(v, str):
        return default
    return re.sub(r"[\x00-\x1f\x7f]", " ", v).strip()[:limit]


def _strings(v: Any, allowed: Optional[Sequence[str]] = None, pattern: Optional[re.Pattern] = None,
             limit: int = 50) -> List[str]:
    if not isinstance(v, list):
        return []
    out = [x for x in v if isinstance(x, str) and (allowed is None or x in allowed) and (pattern is None or pattern.match(x))]
    return list(dict.fromkeys(out))[:limit]


def _int(v: Any, lo: int, hi: int) -> Optional[int]:
    return v if type(v) is int and lo <= v <= hi else None


def _tasks(raw: Dict[str, Any], allowed: Sequence[str], default: Sequence[str]) -> List[str]:
    tasks = raw.get("tasks", list(default))
    if not isinstance(tasks, list) or not tasks or any(t not in allowed for t in tasks):
        raise ContractError(f"tasks: {' | '.join(allowed)}")
    return list(dict.fromkeys(tasks))


# ------------------------------------------------------------------ per-capability entry shapes

IMAGE_TASKS = ("generate", "edit", "style", "inpaint", "upscale", "remove_background", "segment")
VIDEO_TASKS = ("text_to_video", "image_to_video", "video_to_video")
AUDIO_TASKS = ("music", "sound")
MODEL3D_TASKS = ("text_to_3d", "image_to_3d")
VISION_TASKS = ("faces", "objects")
LLM_KINDS = ("chat", "embedding", "rerank", "sparse")
TOOL_RISKS = ("read", "write", "external", "execute")      # from harmless to "runs code / changes things"
ADVICE_KINDS = ("use_case", "dimension")
_DIM = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


def _image(raw):
    steps = raw.get("steps") if isinstance(raw.get("steps"), dict) else {}
    tasks = _tasks(raw, IMAGE_TASKS, ["generate"])
    # input images a model takes (/v1/images/edits; e.g. a background + four figures); text to image takes none
    max_images = _int(raw.get("max_images"), 0, 16)
    if max_images is None:
        max_images = 0 if tasks == ["generate"] else 1
    return {"tasks": tasks, "max_images": max_images,
            # what a prompt enhancer takes as `medium` (+ `brief`) instead of a layout (image-serve's MOSS)
            "media": _strings(raw.get("media"), pattern=re.compile(r"^[a-z][a-z0-9_]{0,31}$"), limit=20),
            "aspect_ratios": _strings(raw.get("aspect_ratios"), pattern=_ASPECT) or ["1:1"],
            "text_in_image": raw.get("text_in_image") is True, "layout": raw.get("layout") is True,
            # takes `loras` (GET /v1/images/loras lists them; the plugin's `loras` endpoint)
            "loras": raw.get("loras") is True,
            "steps": {"default": _int(steps.get("default"), 1, 200), "adjustable": steps.get("adjustable") is not False,
                      "max": _int(steps.get("max"), 1, 200)}}


def _video(raw):
    return {"tasks": _tasks(raw, VIDEO_TASKS, ["text_to_video"]), "max_seconds": _int(raw.get("max_seconds"), 1, 600),
            "min_seconds": _int(raw.get("min_seconds"), 1, 600), "default_seconds": _int(raw.get("default_seconds"), 1, 600),
            "resolutions": _strings(raw.get("resolutions"), pattern=_SIZE), "fps": _int(raw.get("fps"), 1, 120),
            "audio": raw.get("audio") is True,      # the video comes with sound
            # SageAttention: true/false = can be switched per job (`sage_attention`) and this is its default; null = not offered
            "sage_attention": raw.get("sage_attention") if isinstance(raw.get("sage_attention"), bool) else None,
            "loras": _strings(raw.get("loras"), pattern=re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,120}$"), limit=200),
            # whose prompt rules POST /v1/video/prompt follows for this model (backend/video_prompt.py GUIDES)
            "prompt_guide": raw["prompt_guide"] if isinstance(raw.get("prompt_guide"), str)
            and re.match(r"^[a-z0-9][a-z0-9.-]{0,31}$", raw["prompt_guide"]) else None,
            "steps": _video_steps(raw.get("steps"))}


def _video_steps(raw):
    """{default, min, max, adjustable}: `steps` can be set per job within min..max; None = fixed by the plugin."""
    if not isinstance(raw, dict) or raw.get("adjustable") is False:
        return None
    d, lo, hi = (_int(raw.get(k), 1, 200) for k in ("default", "min", "max"))
    if d is None or lo is None or hi is None or not lo <= d <= hi:
        return None
    return {"default": d, "min": lo, "max": hi, "adjustable": True}


def _audio(raw):
    return {"tasks": _tasks(raw, AUDIO_TASKS, ["music"]), "max_seconds": _int(raw.get("max_seconds"), 1, 3600),
            "min_seconds": _int(raw.get("min_seconds"), 1, 3600), "default_seconds": _int(raw.get("default_seconds"), 1, 3600),
            "lyrics": raw.get("lyrics") is True}


def _tts(raw):
    modes = raw.get("modes") if isinstance(raw.get("modes"), list) else []
    return {"languages": _strings(raw.get("languages"), pattern=_LANG, limit=200),
            "params": _strings(raw.get("params"), pattern=re.compile(r"^[a-z][a-z0-9_]{0,31}$"), limit=16),
            "modes": [m for m in modes if isinstance(m, dict)][:20], "loaded": raw.get("loaded") is True,
            "default_reference": raw.get("default_reference") is True}


def _stt(raw):
    fields = raw.get("fields") if isinstance(raw.get("fields"), list) else []
    return {"loaded": raw.get("loaded") is True, "outputs": _strings(raw.get("outputs"), limit=10),
            "fields": [f for f in fields if isinstance(f, dict) and isinstance(f.get("name"), str)][:30]}


def _documents(raw):
    return {"modes": _strings(raw.get("modes"), pattern=re.compile(r"^[a-z][a-z_-]{0,40}$")),
            "inputs": _strings(raw.get("inputs"), allowed=("image", "pdf", "epub", "docx", "html", "text"))}


def _translate(raw):
    return {"languages": _strings(raw.get("languages"), pattern=_LANG, limit=500)}


def _moderation(raw):
    return {"categories": _strings(raw.get("categories"), pattern=re.compile(r"^[a-z][a-z0-9_/-]{0,40}$"))}


def _model3d(raw):
    return {"tasks": _tasks(raw, MODEL3D_TASKS, ["image_to_3d"]),
            "formats": _strings(raw.get("formats"), allowed=("glb", "gltf", "obj", "ply", "stl", "usdz"))}


def _vision(raw):
    emb = raw.get("embedding") if isinstance(raw.get("embedding"), dict) else None
    th = emb.get("thresholds") if emb and isinstance(emb.get("thresholds"), dict) else {}
    # what a face embedding is: vectors of different models (or versions) are never comparable -- apps store
    # `model` next to each vector and re-embed when it changes
    embedding = {"model": _text(emb.get("model"), 80), "dim": _int(emb.get("dim"), 1, 8192),
                 "metric": "cosine" if emb.get("metric", "cosine") == "cosine" else _text(emb.get("metric"), 20),
                 "thresholds": {k: float(v) for k, v in th.items()
                                if k in ("maybe", "likely") and type(v) in (int, float) and -1 <= v <= 1}} \
        if emb and _text(emb.get("model"), 80) else None
    return {"tasks": _tasks(raw, VISION_TASKS, ["faces"]), "max_images": _int(raw.get("max_images"), 1, 64) or 1,
            "embedding": embedding, "open_vocabulary": raw.get("open_vocabulary") is True}


def _ocr(raw):
    return {"languages": _strings(raw.get("languages"), pattern=_LANG)}


def _realtime(raw):
    return {"voices": _strings(raw.get("voices"), pattern=_TOKEN), "languages": _strings(raw.get("languages"), pattern=_LANG)}


def _advice(raw):
    kind = raw.get("kind", "use_case")
    if kind not in ADVICE_KINDS:
        raise ContractError(f"kind: {' | '.join(ADVICE_KINDS)}")
    return {"kind": kind, "dimensions": _strings(raw.get("dimensions"), pattern=_DIM),
            "languages": _strings(raw.get("languages"), pattern=_LANG)}


def _kind_from_name(name: Any) -> str:
    """A standard OpenAI server's /models says nothing about the kind (Ollama, LM Studio): guess from the name."""
    n = name.lower() if isinstance(name, str) else ""
    return "rerank" if "rerank" in n else "embedding" if "embed" in n else "chat"


def _llm(raw):
    kind = raw.get("kind") or _kind_from_name(raw.get("id"))
    if kind not in LLM_KINDS:
        raise ContractError(f"kind: {' | '.join(LLM_KINDS)}")
    ctx = raw.get("context_length")
    return {"kind": kind, "context_length": ctx if type(ctx) is int and 0 < ctx <= 10_000_000 else None,
            "thinking": raw.get("thinking") is True, "vision": raw.get("vision") is True}


_SHAPES: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "llm": _llm, "image": _image, "video": _video, "audio": _audio, "tts": _tts, "stt": _stt,
    "documents": _documents, "translate": _translate, "moderation": _moderation, "model3d": _model3d,
    "realtime": _realtime, "vision": _vision, "advice": _advice, "ocr": _ocr,
}


def _tool(item: Dict[str, Any]) -> Dict[str, Any]:
    """One MCP tool (tools/list): name -> id; without a known risk it counts as the riskiest kind."""
    name = item.get("name")
    if not isinstance(name, str) or not _TOOL_ID.match(name):
        raise ContractError(f"invalid tool name {name!r}")
    risk = item.get("risk") if item.get("risk") in TOOL_RISKS else "execute"
    schema = item.get("inputSchema") if isinstance(item.get("inputSchema"), dict) else {"type": "object"}
    return {"id": name, "label": _text(item.get("title"), 120) or name, "description": _text(item.get("description"), 1000),
            "risk": risk, "input_schema": schema, "available": True,
            # added 2026-12-10: the plugin wants a person's yes for every call (e.g. sending mail), whatever the owner set
            "always_ask": item.get("confirm") == "always",
            # added 2026-12-11: the tool reads the owner's own data (mail, notes, files ...) and what, in a few words --
            # agents through the MCP endpoint don't get it unless the owner allows it (tool_rules.offered)
            "personal": item.get("personal") is True, "reads": _text(item.get("reads"), 160)}


def _common(item: Dict[str, Any], capability: str) -> Dict[str, Any]:
    eid = item.get("id")
    pattern = _LLM_ID if capability == "llm" else _ENTRY_ID
    if not isinstance(eid, str) or not pattern.match(eid) or "//" in eid or ".." in eid.split("/") \
            or any(seg in ("", ".", "..") for seg in eid.split("/")):
        raise ContractError(f"invalid id {eid!r}")
    cu = item.get("commercial_use")
    return {"id": eid, "label": _text(item.get("label") or item.get("name"), 120) or eid,
            "description": _text(item.get("description"), 500),
            # an OpenAI /models list only names what the server can serve right now
            "available": True if capability == "llm" else item.get("available") is True,
            "license": _text(item.get("license"), 60), "commercial_use": cu if isinstance(cu, bool) else None,
            "default": item.get("default") is True,
            "aliases": _strings(item.get("aliases"), pattern=re.compile(r"^[A-Za-z0-9._-]{1,128}$"), limit=10)}


def normalize_catalog(capability: str, plugin_id: str, raw: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """A plugin's catalog answer -> (checked entries tagged with the plugin, errors). Never raises."""
    spec = CAPABILITIES.get(capability)
    if spec is None or spec["list"] is None:
        return [], [f"{capability} has no catalog"]
    key = spec["list"]
    items = raw.get(key) if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], [f"{plugin_id}: catalog must be an object with a {key!r} list"]
    entries, errors = [], []
    if len(items) > MAX_ENTRIES:
        errors.append(f"{plugin_id}: only the first {MAX_ENTRIES} of {len(items)} entries")
        items = items[:MAX_ENTRIES]
    for i, item in enumerate(items):
        try:
            if not isinstance(item, dict):
                raise ContractError("not an object")
            if capability == "tools":
                entry = _tool(item)
            else:
                entry = {**_common(item, capability), **_SHAPES[capability](item)}
            entries.append({**entry, "plugin": plugin_id})
        except ContractError as e:
            errors.append(f"{plugin_id}: entry {i}: {e}")
    return entries, errors


def merge_catalogs(parts: Sequence[Tuple[str, List[Dict[str, Any]]]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Several plugins' entries -> one list. Plugins in id order (stable, not "whoever answered first"); an id
    belongs to the first plugin that lists it -- a later plugin can't take it over."""
    merged, owner, clashes = [], {}, []
    for plugin_id, entries in sorted(parts, key=lambda p: p[0]):
        for e in entries:
            if e["id"] in owner:
                clashes.append({"id": e["id"], "kept": owner[e["id"]], "ignored": plugin_id})
                continue
            owner[e["id"]] = plugin_id
            merged.append(e)
    return merged, clashes


# ------------------------------------------------------------------ advice (which model for what)

def _num(v: Any, lo: float, hi: float) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi else None


def _advice_model(m: Any) -> Dict[str, Any]:
    if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not _LLM_ID.match(m["id"]):
        raise ContractError(f"invalid model id {m.get('id') if isinstance(m, dict) else m!r}")
    score = _num(m.get("score"), 0, 1)
    if score is None:
        raise ContractError(f"{m['id']}: score 0..1")
    dims = {}
    for d, c in (m.get("dimensions") or {}).items() if isinstance(m.get("dimensions"), dict) else ():
        if _DIM.match(d) and isinstance(c, dict) and _num(c.get("score"), 0, 1) is not None:
            ci = c.get("ci") if isinstance(c.get("ci"), list) and len(c["ci"]) == 2 else None
            dims[d] = {"score": _num(c["score"], 0, 1), "n": _int(c.get("n"), 0, 10**9),
                       "ci": [_num(x, 0, 1) for x in ci] if ci else None,
                       "templates": _int(c.get("templates"), 0, 10**6),
                       "templates_total": _int(c.get("templates_total"), 0, 10**6)}
    speed = []
    for r in m.get("speed") if isinstance(m.get("speed"), list) else []:
        if isinstance(r, dict) and _text(r.get("gpu"), 80):
            speed.append({"gpu": _text(r["gpu"], 80), "ctx": _int(r.get("ctx"), 1, 10**8),
                          "covers_ctx": r.get("covers_ctx") is True,
                          "gen_tps": _num(r.get("gen_tps"), 0, 10**6), "gen_n": _int(r.get("gen_n"), 0, 10**9),
                          "prefill_tps": _num(r.get("prefill_tps"), 0, 10**7),
                          "prefill_n": _int(r.get("prefill_n"), 0, 10**9)})
    mem = m.get("memory")
    memory = {"vram_mb": _int(mem.get("vram_mb"), 1, 10**8), "gpu": _text(mem.get("gpu"), 80),
              "ctx": _int(mem.get("ctx"), 1, 10**8), "covers_ctx": mem.get("covers_ctx") is True,
              "n": _int(mem.get("n"), 0, 10**9)} if isinstance(mem, dict) and _int(mem.get("vram_mb"), 1, 10**8) else None
    return {"id": m["id"], "rank": _int(m.get("rank"), 1, 10**6), "tier": _int(m.get("tier"), 1, 10**6),
            "score": score, "coverage": _num(m.get("coverage"), 0, 1), "reliable": m.get("reliable") is True,
            "dimensions": dims, "speed": speed[:16], "memory": memory, "file_mb": _int(m.get("file_mb"), 0, 10**8),
            "warnings": [_text(w, 200) for w in (m.get("warnings") or [])[:10] if isinstance(w, str)]}


def normalize_recommendation(plugin_id: str, raw: Any) -> Tuple[Dict[str, Any], List[str]]:
    """An advice plugin's `recommend` answer -> (checked, errors): ranked `models` (score, per-dimension evidence,
    measured speed per GPU, measured memory), `excluded` with the reason for each, the `domain` it ranked for.
    A row that doesn't check out is dropped and reported, the rest still answer."""
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise ContractError(f"{plugin_id}: recommendation must be an object with a 'models' list")
    models, errors = [], []
    for i, m in enumerate(raw["models"][:MAX_LIMIT_ADVICE]):
        try:
            models.append(_advice_model(m))
        except ContractError as e:
            errors.append(f"{plugin_id}: model {i}: {e}")
    excluded = [{"id": e["id"], "score": _num(e.get("score"), 0, 1), "reason": _text(e.get("reason"), 300)}
                for e in (raw.get("excluded") if isinstance(raw.get("excluded"), list) else [])[:MAX_ENTRIES]
                if isinstance(e, dict) and isinstance(e.get("id"), str) and _LLM_ID.match(e["id"])]
    dom = raw.get("domain") if isinstance(raw.get("domain"), dict) else {}
    weights = dom.get("weights") if isinstance(dom.get("weights"), dict) else {}
    return {"object": "advice.recommendation",
            "domain": {"id": _text(dom.get("id"), 64) or None, "label": _text(dom.get("label"), 120),
                       "weights": {d: _num(w, 0, 1000) for d, w in weights.items()
                                   if isinstance(d, str) and _DIM.match(d) and _num(w, 0, 1000) is not None}},
            "language": raw["language"] if isinstance(raw.get("language"), str) and _LANG.match(raw["language"]) else None,
            "ctx": _int(raw.get("ctx"), 1, 10**8), "models": models, "excluded": excluded,
            "notes": [_text(n, 300) for n in (raw.get("notes") or [])[:10] if isinstance(n, str)],
            "source": _text(raw.get("source"), 60) or plugin_id, "data_as_of": _text(raw.get("data_as_of"), 40) or None,
            "provider": plugin_id}, errors


# ------------------------------------------------------------------ status (what a plugin holds)

_HOST = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")
_HTTPS = re.compile(r"^https://[a-z0-9.-]{1,253}(/[A-Za-z0-9._~/-]{0,200})?$")


_SETTINGS_PATH = re.compile(r"^/[A-Za-z0-9/_.-]{0,100}$")


def settings_path(status_raw: Any) -> Optional[str]:
    """The settings address a plugin's status answer names (backend/plugins/settings.py): a plain path on the plugin's
    own port, or None. Here and not in settings.py: plugins load this file on its own in their contract tests."""
    p = status_raw.get("settings") if isinstance(status_raw, dict) else None
    if not isinstance(p, str) or not _SETTINGS_PATH.match(p) or ".." in p or "//" in p:
        return None
    return p


def normalize_status(raw: Any) -> Dict[str, Any]:
    """A plugin's status answer -> checked. Unreadable = busy (the GPU manager then touches nothing of it).
    `workers` are the plugin's processes holding models (the GPU manager attributes VRAM by them); `domain` and
    `overview`: a plugin's own public name and page, shown to the owner."""
    if not isinstance(raw, dict):
        return {"busy": True, "ready": False, "facts": [], "workers": [], "domain": None, "overview": None, "loading": None,
                "settings": None}
    facts = []
    for f in raw.get("facts") if isinstance(raw.get("facts"), list) else []:
        if isinstance(f, dict):
            facts.append({"label": _text(f.get("label"), 60), "value": _text(f.get("value"), 200)})
        elif isinstance(f, str):
            facts.append({"label": "", "value": _text(f, 200)})
    workers = []
    for w in raw.get("workers") if isinstance(raw.get("workers"), list) else []:
        if not isinstance(w, dict) or not isinstance(w.get("id"), str) or not _ENTRY_ID.match(w["id"]):
            continue
        last = w.get("last_used")
        workers.append({"id": w["id"], "label": _text(w.get("label"), 120) or w["id"],
                        "pid": w["pid"] if type(w.get("pid")) is int and w["pid"] > 1 else None,
                        "busy": w.get("busy") is True, "loaded": w.get("loaded") is True,
                        "gpu": w["gpu"] if type(w.get("gpu")) is int and 0 <= w["gpu"] < 64 else None,
                        "last_used": float(last) if isinstance(last, (int, float)) and not isinstance(last, bool) and last > 0 else None})
    domain = raw.get("domain") if isinstance(raw.get("domain"), str) and _HOST.match(raw["domain"]) else None
    overview = raw.get("overview") if isinstance(raw.get("overview"), str) and _HTTPS.match(raw["overview"]) else None
    # ready: serving right now without loading first (missing = ready) -- a model server that is stopped or still
    # loading says false
    # loading: what the plugin is loading right now (a model download or load can take minutes; its status keeps
    # answering meanwhile -- owner's Mac test 2026-12-08), for a progress display instead of "not reachable"
    ld = raw.get("loading")
    loading = None
    if isinstance(ld, dict):
        def mb(v):
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 10**7 else None
        loading = {"what": _text(ld.get("what"), 120), "done_mb": mb(ld.get("done_mb")), "total_mb": mb(ld.get("total_mb")),
                   "since_s": mb(ld.get("since_s")), "message": _text(ld.get("message"), 200)}
    return {"busy": raw.get("busy") is True, "ready": raw.get("ready") is not False, "facts": facts[:6],
            "workers": workers[:50], "domain": domain,
            "overview": overview, "loading": loading,
            # settings: where the plugin's settings are (a path on its own port; backend/plugins/settings.py)
            "settings": settings_path(raw)}


# ------------------------------------------------------------------ downloads a plugin offers

_TASK = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


def normalize_install(raw: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """A plugin's install list (GET {install}) -> (checked items, errors). Never raises. Only what's shown and the
    item id the owner may ask for -- no URLs or paths: which files, from where and with which checksum is the
    plugin's own business (it ships that list)."""
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], ["install list must be an object with an 'items' list"]
    out, errors = [], []
    for i, item in enumerate(items[:MAX_ENTRIES]):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not _ENTRY_ID.match(item["id"]):
            errors.append(f"item {i}: invalid id {item.get('id') if isinstance(item, dict) else item!r}")
            continue
        state = item.get("state") if item.get("state") in INSTALL_STATES else "missing"
        out.append({"id": item["id"], "label": _text(item.get("label"), 120) or item["id"],
                    "description": _text(item.get("description"), 300), "size_mb": _int(item.get("size_mb"), 0, 10_000_000),
                    "done_mb": _int(item.get("done_mb"), 0, 10_000_000), "state": state,
                    "error": _text(item.get("error"), 300), "license": _text(item.get("license"), 60),
                    # what it is for (a page preselects what fits its purpose) and whether the plugin suggests it on
                    # this machine (owner 2026-12-08: the image plugin's setup fetched an image model for someone
                    # who wanted videos) -- added; a plugin without them: no tasks, not suggested, fit unknown
                    "tasks": [t for t in (item.get("tasks") if isinstance(item.get("tasks"), list) else [])[:12]
                              if isinstance(t, str) and _TASK.match(t)],
                    "suggested": item.get("suggested") is True,
                    "fits": item["fits"] if isinstance(item.get("fits"), bool) else None,
                    "why": _text(item.get("why"), 200)})
    return out, errors


# ------------------------------------------------------------------ long jobs (one pattern for all)

def normalize_job(raw: Any) -> Dict[str, Any]:
    """A plugin's job status (GET {jobs}/{id}) -> checked. Result files are only paths on the plugin itself; the
    gateway fetches them from there and hands them on -- a plugin can't make anyone download from elsewhere."""
    if not isinstance(raw, dict):
        raise ContractError("job status must be an object")
    jid = raw.get("id")
    if not isinstance(jid, str) or not _JOB_ID.match(jid):
        raise ContractError("job id: letters, digits, _ and -")
    status = raw.get("status")
    if status not in JOB_STATUSES:
        raise ContractError(f"job status: {' | '.join(JOB_STATUSES)}")
    progress = raw.get("progress")
    if progress is not None and (isinstance(progress, bool) or not isinstance(progress, (int, float)) or not 0 <= progress <= 1):
        raise ContractError("job progress: 0..1")
    result = None
    if isinstance(raw.get("result"), dict):
        res = raw["result"]
        files = []
        for f in res.get("files") or []:
            if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not _FILE.match(f["name"]):
                raise ContractError("result file: {name, type, url}")
            ftype = f.get("type") if isinstance(f.get("type"), str) and _MIME.match(f["type"]) else "application/octet-stream"
            files.append({"name": f["name"], "type": ftype, "url": _path(f.get("url"), "result file url")})
        result = {"files": files[:100]}
        if isinstance(res.get("text"), str):
            result["text"] = res["text"][:1_000_000]
        if isinstance(res.get("data"), dict):
            result["data"] = res["data"]
    return {"id": jid, "status": status, "progress": float(progress) if progress is not None else None,
            "message": _text(raw.get("message"), 300), "result": result,
            "error": _text(raw.get("error"), 500) or None}
