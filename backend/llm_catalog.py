"""GET /v1/llm/models: every language model the gateway can reach, for apps to pick from (owner, 2026-10-20:
the Playground should offer everything that runs through the gateway; it listed only local files, without
Strata or device-only models, and put embedding models into the chat list). Pure: the gateway passes in
what it found (local files with their header traits, running instances, device snapshots, llm plugins' models).

Vocabulary:
- kind   chat | embedding | rerank | decision | base (a model without a chat template: completion-only, e.g. YuE
         music; decision = answers typed questions with probabilities on /v1/systemone, e.g. LiquidAI's d1, 2026-10-30)
         -- from the GGUF header (pooling type, classifier head, encoder architecture, chat template); for a
         file that only lives on a device, from its name (`kind_source: "name"`).
- where  the places a model can run: local (this machine), device (an enrolled node, via the gateway's
         routing), plugin (an llm plugin's own server, e.g. Strata; `exclusive` when it owns every GPU while it
         runs).
Tests: tests/unit/test_llm_catalog.py."""
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from backend.thinking_rules import EFFORT_SCALE, describe, model_thinking

_ENCODER_ARCHS = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "xlm-roberta",
                  "modern-bert", "neo-bert", "t5encoder"}
_QUANT = re.compile(r"[-._]((?:I?Q\d+(?:_[A-Z0-9]+)*)|(?:[BF]F?16)|F32|MXFP4(?:_MOE)?)$", re.IGNORECASE)


def classify(metadata: Optional[Mapping[str, Any]], name: str) -> str:
    lname = name.lower()
    if metadata is None:
        if "rerank" in lname:
            return "rerank"
        if "embed" in lname or re.search(r"(^|[-_.])(bge|e5|gte)([-_.]|$)", lname):
            return "embedding"
        return "chat"
    arch = metadata.get("general.architecture") or ""
    if f"{arch}.decision.type" in metadata:   # llama.cpp's mark of a native decision model (server-decision.cpp)
        return "decision"
    pooling = metadata.get(f"{arch}.pooling_type")
    if pooling == 4 or f"{arch}.classifier.output_labels" in metadata or "rerank" in lname:
        return "rerank"
    if pooling in (1, 2, 3) or arch in _ENCODER_ARCHS:
        return "embedding"
    if "tokenizer.chat_template" not in metadata:
        return "base"
    return "chat"


def traits(metadata: Mapping[str, Any], name: str) -> Dict[str, Any]:
    template = metadata.get("tokenizer.chat_template") or ""
    template = template if isinstance(template, str) else ""
    return {"kind": classify(metadata, name), "arch": metadata.get("general.architecture"),
            "thinking": "enable_thinking" in template or "<think>" in template or "reasoning" in template,
            # switched by chat_template_kwargs (enable_thinking / reasoning_effort): no extra prompt line needed
            "thinking_control": "enable_thinking" in template or "reasoning_effort" in template,
            # speaks: listens and answers with a voice on /v1/realtime (LFM3-Audio/Omni carry a TTS template, 2026-11-03)
            "speech": "tokenizer.chat_template.tts" in metadata or "<|audio_out|>" in template,
            "layers": loop_layers(metadata),
            "effort_off": effort_off(template),
            # what reasoning_effort takes (backend/thinking_rules.py checks calls against it)
            "reads_effort": "reasoning_effort" in template,
            "reads_enable_thinking": "enable_thinking" in template,
            "effort_levels": effort_levels(template),
            "effort_numeric": "reasoning_effort" in template and bool(re.search(r"\|\s*float", template))}


def effort_levels(template: str) -> List[str]:
    """The levels reasoning_effort takes, in the scale's order: the keys of the template's effort map (Glimmer:
    low..xhigh; Inkling 2: none..max), else the words of a `not in (...)` tuple plus those compared with `==`
    (Qwen3.8: xhigh, medium, low, and high read as xhigh). [] when the template names none (gpt-oss, Gemma)."""
    if "reasoning_effort" not in template:
        return []
    for m in re.finditer(r"\{([^{}]*)\}", template):
        keys = re.findall(r"[\"'](\w+)[\"']\s*:", m.group(1))
        if "low" in keys or "none" in keys:
            return keys
    found = set()
    for m in re.finditer(r"not\s+in\s*\(([^()]*)\)", template):
        words = re.findall(r"[\"'](\w+)[\"']", m.group(1))
        if "low" in words:
            found.update(words)
    if found:
        found.update(w for w in re.findall(r"effort\w*\s*==\s*[\"'](\w+)[\"']", template) if w in EFFORT_SCALE)
    return [w for w in EFFORT_SCALE if w in found] + sorted(w for w in found if w not in EFFORT_SCALE)


def effort_off(template: str) -> Optional[str]:
    """What the gateway sends as reasoning_effort for thinking off, for a template that reads reasoning_effort from an
    effort map and ignores enable_thinking: its "none" (Inkling 2), else its lowest level (Muse Glimmer 1.5: low --
    without it the template defaults to xhigh, and "none" raises an error). gpt-oss names its level in the prompt, with
    no map -- nothing for it, as before."""
    if "reasoning_effort" not in template:
        return None
    for level in ("none", "minimal", "low"):
        if re.search(rf"[\"']{level}[\"']\s*:", template):
            return level
    return None


def loop_layers(metadata: Mapping[str, Any]) -> Optional[Dict[str, int]]:
    """Looped models (inkling2_loop: `<arch>.loop.count` passes over layers start..end): llama.cpp makes one cache slot
    per pass, physical + (count - 1) * (end - start); spreading over GPUs needs both (backend/gpu_split.py)."""
    arch = metadata.get("general.architecture")
    try:
        n, count = int(metadata[f"{arch}.block_count"]), int(metadata[f"{arch}.loop.count"])
        start, end = int(metadata[f"{arch}.loop.start"]), int(metadata[f"{arch}.loop.end"])
    except (KeyError, TypeError, ValueError):
        return None
    if count < 2 or not 0 <= start < end <= n:
        return None
    return {"physical": n, "slots": n + (count - 1) * (end - start), "loop_start": start}


def pretty_label(name: str) -> Tuple[str, Optional[str]]:
    stem = name[:-5] if name.lower().endswith(".gguf") else name
    m = _QUANT.search(stem)
    if not m:
        return stem, None
    return stem[:m.start()], m.group(1).upper()


def _row(name: str) -> Dict[str, Any]:
    label, quant = pretty_label(name)
    return {"id": name, "label": label, "quant": quant, "kind": "chat", "kind_source": "name", "arch": None,
            "size_mb": None, "context_length": None, "vision": False, "mtp": False, "thinking": False,
            "speech": False, "exclusive": False, "where": [], "loaded": False,
            # how a caller steers its thinking (backend/thinking_rules.describe); None = not known (devices, plugins)
            "reasoning": None}


def build_catalog(local: Iterable[Mapping[str, Any]], loaded_local: Mapping[str, Mapping[str, Any]],
                  devices: Iterable[Mapping[str, Any]], plugins: Iterable[Mapping[str, Any]] = (),
                  plugin_states: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    rows: Dict[str, Dict[str, Any]] = {}
    for m in local:
        r = rows.setdefault(m["name"], _row(m["name"]))
        t = m.get("traits") or {}
        r.update(kind=t.get("kind") or classify(None, m["name"]), kind_source="header" if t else "name",
                 arch=t.get("arch"), thinking=bool(t.get("thinking")), speech=bool(t.get("speech")), size_mb=m.get("size_mb"),
                 context_length=m.get("context_length"), vision=bool(m.get("vision")), mtp=bool(m.get("mtp")),
                 reasoning=describe(model_thinking(t)) if t and (t.get("kind") or "chat") == "chat" else None)
        if m.get("adapters"):     # LoRA adapters, picked per request as <id>+<name> (backend/llm_adapters.py)
            r["adapters"] = [{"name": a, "id": f"{m['name']}+{a}"} for a in m["adapters"]]
        if m.get("adapter_warnings"):
            r["adapter_warnings"] = list(m["adapter_warnings"])
        inst = loaded_local.get(m["name"])
        place = {"place": "local", "loaded": inst is not None}
        if inst is not None:
            place.update(gpu_id=inst.get("gpu_id"), ctx_size=inst.get("ctx_size"))
        r["where"].append(place)
    for d in devices:
        ready = {i.get("model") for i in d.get("instances") or [] if i.get("state") == "ready"}
        for name, size in (d.get("models") or {}).items():
            r = rows.get(name)
            if r is None:
                r = rows[name] = _row(name)
                r.update(kind=classify(None, name), size_mb=size or None)
            r["where"].append({"place": "device", "node": d["id"], "online": bool(d.get("online")),
                               "loaded": name in ready})
    for e in plugins:   # a plugin's id never takes over a local file's row (those are .gguf names)
        if e["id"] in rows:
            continue
        ps = (plugin_states or {}).get(e["plugin"]) or {}
        state = ps.get("state") or "stopped"
        r = rows[e["id"]] = _row(e["id"])
        r.update(label=e.get("label") or e["id"], quant=None, kind=e.get("kind") or "chat", kind_source="plugin",
                 thinking=bool(e.get("thinking")), vision=bool(e.get("vision")), context_length=e.get("context_length"),
                 exclusive=bool(ps.get("exclusive")), aliases=list(e.get("aliases") or []),
                 description=e.get("description") or "", license=e.get("license") or None,
                 commercial_use=e.get("commercial_use"),
                 where=[{"place": "plugin", "plugin": e["plugin"], "name": ps.get("name") or e["plugin"], "state": state,
                         "loaded": state == "ready"}])
    for r in rows.values():
        r["loaded"] = any(p.get("loaded") for p in r["where"])
    order = {"chat": 0, "base": 1, "embedding": 2, "rerank": 3, "decision": 4}
    models = sorted(rows.values(), key=lambda r: (order.get(r["kind"], 9), not r["exclusive"], r["label"].lower(), r["id"]))
    return {"models": models}
