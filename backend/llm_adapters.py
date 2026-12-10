"""LoRA adapters for language models, picked per request (2026-12-03). Pure rules; the scan of the adapter folders
(LLAMA_LORA_DIRS) and the GGUF reading are at the bottom (`scan`), tests tests/unit/test_llm_adapters.py.

How it is used (until 2026-12-10; since then a load brings only the adapter the request names, see `to_load`):
a model with fitting adapters is loaded once with all of them, switched off
(`--lora a,b --lora-init-without-apply`; repeated --lora flags keep only the last in llama.cpp b13004); a request names one -- `<model>+<adapter>` as the model name (works
for every client that only lets you set a model) or the field `adapter` -- and gets llama-server's per-request
`lora: [{id, scale}]`, 1 for that one, 0 for the rest. No reload between adapters. llama-server rebuilds a slot's
prompt cache when the adapter changes, so mixing adapters on one slot costs a full prefill per switch (agents with a
long context: use more slots, or keep one adapter per run).

Which adapters belong to a model: identity first, shapes as the check --
- the adapter's base: general.base_model.0.* when it says so, else its basename + size label (harness-hub's GGUFs:
  "Qwen3.8" + "27B");
- the model's own name (general.name or basename + size label) against its base (general.base_model.0.name): equal or
  no base given -> it IS the base; else it is a fine-tune (ThinkingCap Qwen3.8 27B: base "Qwen3.8 27B") and an
  adapter trained on the base is not loaded onto it -- a warning in the model catalog instead (a harness author: same
  shapes, but such adapters often work badly on a fine-tune);
- shapes: same architecture, no block beyond the model's, the model's width among the adapter's input sizes. An
  adapter naming no base at all is offered on shapes alone, with a warning."""
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,39}$")
_TAIL = re.compile(r"(-(lora|adapter|adapted))+$")
_PRECISION = re.compile(r"-(f16|bf16|f32|q8_0|q4_0)$")


def _norm(s: Optional[str]) -> str:
    return re.sub(r"[\s_\-]+", " ", (s or "").strip().lower())


def _joined(meta: Mapping[str, Any], name_key: str = "general.basename") -> str:
    """basename + size label, without the size twice ("Qwen3.8-27B" + "27B")."""
    base, size = _norm(meta.get(name_key)), _norm(meta.get("general.size_label"))
    if not base:
        return ""
    return base if not size or base.endswith(size) else f"{base} {size}"


def split_model_name(name: str, is_model: Callable[[str], bool]) -> Tuple[str, Optional[str]]:
    """'<model>+<adapter>' -> (model, adapter); a model file whose own name has a '+' stays whole."""
    if "+" not in name or is_model(name):
        return name, None
    model, _, adapter = name.rpartition("+")
    adapter = adapter.lower()
    if not model or not NAME_RE.match(adapter):
        raise ValueError(f"adapter name {adapter!r}: 1-40 of a-z 0-9 . _ - after the '+'")
    return model, adapter


def check_name(adapter: str) -> str:
    adapter = (adapter or "").lower()
    if not NAME_RE.match(adapter):
        raise ValueError(f"adapter name {adapter!r}: 1-40 of a-z 0-9 . _ -")
    return adapter


def name_from_file(path: str, base_hint: str = "") -> str:
    stem = os.path.basename(path)
    stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
    s = stem.lower()
    s = _PRECISION.sub("", s)
    s = _TAIL.sub("", s)
    s = _PRECISION.sub("", s)
    s = _TAIL.sub("", s)
    # cut the base model's name in front ("qwen3.8-27b-")
    m = re.match(r"^.*?-\d+(\.\d+)?b-(.+)$", s)
    if m:
        s = m.group(2)
    s = re.sub(r"[^a-z0-9._-]+", "-", s).strip("-._")[:40]
    return s or "adapter"


@dataclass(frozen=True)
class Adapter:
    path: str
    name: str
    arch: Optional[str]
    base: str                      # normalised base model it was trained on ("" = says nothing)
    max_block: Optional[int]
    in_dims: FrozenSet[int] = field(default_factory=frozenset)
    size_mb: int = 0

    @classmethod
    def from_header(cls, path: str, meta: Mapping[str, Any], shapes: Mapping[str, Any], size_mb: int = 0) -> "Adapter":
        base = _norm(meta.get("general.base_model.0.name")) if meta.get("general.base_model.count") else ""
        base = base or _joined(meta)
        name = meta.get("general.name") or ""
        if not base and re.match(r"^[\w.-]+/[\w.-]+$", name):
            # llama.cpp's convert_lora_to_gguf.py --base-model-id: general.name = "<org>/<base model>"
            base = _norm(name.split("/", 1)[1])
        return cls(path=path, name=name_from_file(path), arch=meta.get("general.architecture"), base=base,
                   max_block=shapes.get("max_block"), in_dims=frozenset(shapes.get("in_dims") or ()), size_mb=size_mb)


def _model_names(meta: Mapping[str, Any]) -> Tuple[str, str]:
    """(the model's own name, the base it was made from) -- normalised."""
    own = _norm(meta.get("general.name")) or _joined(meta)
    base = _norm(meta.get("general.base_model.0.name")) if meta.get("general.base_model.count") else ""
    return own, base or own


def _same(a: str, b: str) -> bool:
    return bool(a and b) and (a == b or a.replace(" ", "") == b.replace(" ", ""))


def fit(adapter: Adapter, model_meta: Mapping[str, Any]) -> Tuple[str, Optional[str]]:
    """('base' | 'shapes' | 'finetune' | 'other' | 'shape-mismatch', why). Offered: base, shapes (with a warning)."""
    arch = model_meta.get("general.architecture")
    if adapter.arch != arch:
        return "other", None
    own, base = _model_names(model_meta)
    if adapter.base and not _same(adapter.base, base):
        return "other", None
    try:
        blocks = int(model_meta.get(f"{arch}.block_count"))
        width = int(model_meta.get(f"{arch}.embedding_length"))
    except (TypeError, ValueError):
        return "shape-mismatch", "the model's header has no block count / width"
    if adapter.max_block is None or adapter.max_block >= blocks or width not in adapter.in_dims:
        return "shape-mismatch", (f"{adapter.name}: its layers or sizes don't fit {model_meta.get('general.name')}")
    if not adapter.base:
        return "shapes", (f"{adapter.name} ({os.path.basename(adapter.path)}) names no base model; offered because "
                          f"its shapes fit")
    if not _same(own, base):
        return "finetune", (f"{adapter.name} ({os.path.basename(adapter.path)}) was trained on {adapter.base}; this "
                            f"model is {model_meta.get('general.name')}, a fine-tune of it -- not loaded")
    return "base", None


def offer(adapters: List[Adapter], model_meta: Mapping[str, Any]) -> Tuple[List[Adapter], List[str]]:
    """The adapters loaded with this model (sorted by name: their llama-server ids) and warnings for the catalog."""
    chosen: Dict[str, Adapter] = {}
    warnings: List[str] = []
    for a in sorted(adapters, key=lambda a: a.path):
        status, why = fit(a, model_meta)
        if status in ("base", "shapes"):
            if a.name in chosen:
                warnings.append(f"two adapters named {a.name}: {chosen[a.name].path} is used, {a.path} is not")
                continue
            chosen[a.name] = a
            if why:
                warnings.append(why)
        elif status in ("finetune", "shape-mismatch") and why and a.base:
            warnings.append(why)
    return [chosen[n] for n in sorted(chosen)], warnings


def lora_field(loaded: List[str], chosen: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """llama-server's per-request `lora`: every loaded adapter by id, 1.0 for the chosen one, all 0.0 for the base.
    Always sent to an instance with adapters: llama.cpp b12818 applies them at 1.0 to a request without `lora`, despite
    --lora-init-without-apply (found 2026-12-03 -- the 'base' answers had the adapter on). None: no adapters."""
    if not loaded:
        if chosen is not None:
            raise KeyError(chosen)
        return None
    if chosen is not None and chosen not in loaded:
        raise KeyError(chosen)
    return [{"id": i, "scale": 1.0 if n == chosen else 0.0} for i, n in enumerate(loaded)]


# --- I/O: the adapter folders --------------------------------------------------------------------------------------

def _shapes(path: str) -> Dict[str, Any]:
    """Highest block index and the input sizes of the lora_a tensors, from the GGUF tensor table."""
    from backend.response_processing import _read_gguf_string, _skip_gguf_value
    max_block, dims = None, set()
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF")
        f.read(4)
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        for _ in range(n_kv):
            _read_gguf_string(f)
            _skip_gguf_value(f, struct.unpack("<I", f.read(4))[0])
        for _ in range(n_tensors):
            name = _read_gguf_string(f)
            nd = struct.unpack("<I", f.read(4))[0]
            d = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            f.seek(12, 1)
            m = re.match(r"blk\.(\d+)\.", name)
            if m:
                max_block = max(max_block or 0, int(m.group(1)))
            if name.endswith("lora_a") and d:
                dims.add(int(d[0]))
    return {"max_block": max_block, "in_dims": dims}


_cache: Dict[str, Tuple[Tuple[float, int], Optional[Adapter]]] = {}


def read_adapter(path: str) -> Optional[Adapter]:
    """An Adapter for a LoRA GGUF (general.type adapter, adapter.type lora); None for anything else. Cached by
    (mtime, size)."""
    from backend.response_processing import read_gguf_header
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (st.st_mtime, st.st_size)
    hit = _cache.get(path)
    if hit and hit[0] == key:
        return hit[1]
    result = None
    try:
        meta = read_gguf_header(path)["metadata"]
        if meta.get("general.type") == "adapter" and meta.get("adapter.type") == "lora":
            result = Adapter.from_header(path, meta, _shapes(path), size_mb=st.st_size >> 20)
    except (OSError, ValueError, struct.error):
        result = None
    _cache[path] = (key, result)
    return result


def scan(dirs: List[str]) -> List[Adapter]:
    out = []
    for d in dirs:
        d = os.path.expanduser(d)
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".gguf"):
                    a = read_adapter(os.path.join(root, f))
                    if a is not None:
                        out.append(a)
    return out


_meta_cache: Dict[str, Tuple[Tuple[float, int], Dict[str, Any]]] = {}


def _model_meta(path: str) -> Dict[str, Any]:
    """The header fields `fit` reads (general.*, <arch>.block_count / .embedding_length), cached by (mtime, size).
    2026-12-03: reading every model's whole header (tokenizer lists included) on each /v1/llm/models made it take
    5-7 s. Raises OSError / ValueError / struct.error for an unreadable file."""
    from backend.response_processing import read_gguf_header
    st = os.stat(path)
    key = (st.st_mtime, st.st_size)
    hit = _meta_cache.get(path)
    if hit and hit[0] == key:
        return hit[1]
    meta = read_gguf_header(path)["metadata"]
    small = {k: v for k, v in meta.items()
             if k.startswith("general.") and not isinstance(v, (list, tuple))
             or k.endswith((".block_count", ".embedding_length"))}
    _meta_cache[path] = (key, small)
    return small


def for_model(model_path: str, dirs: List[str]) -> Tuple[List[Adapter], List[str]]:
    """(adapters loaded with this model, warnings) -- nothing for a model whose header can't be read."""
    if not dirs:
        return [], []
    try:
        meta = _model_meta(model_path)
    except (OSError, ValueError, struct.error):
        return [], []
    return offer(scan(dirs), meta)


def offers_for(models: List[Tuple[str, Optional[str]]], dirs: List[str]) -> Dict[str, Tuple[List[Adapter], List[str]]]:
    """For the catalogs: {model path: (adapters, warnings)} for those of `models` ((path, architecture)) that have
    adapters or warnings. Adapters are scanned once; only models of an architecture some adapter has get their header
    read."""
    adapters = scan(dirs) if dirs else []
    arches = {a.arch for a in adapters}
    out: Dict[str, Tuple[List[Adapter], List[str]]] = {}
    for path, arch in models:
        if arch not in arches:
            continue
        try:
            meta = _model_meta(path)
        except (OSError, ValueError, struct.error):
            continue
        offered, warnings = offer(adapters, meta)
        if offered or warnings:
            out[path] = (offered, warnings)
    return out


def lora_flags(adapters) -> list:
    """llama-server flags for loading these adapters switched off, ids in this order. One --lora with a comma list:
    llama.cpp b13004 keeps only the last of repeated --lora flags (2026-12-10)."""
    if not adapters:
        return []
    paths = [a.path for a in adapters]
    bad = [p for p in paths if "," in p]
    if bad:
        raise ValueError(f"LoRA adapter path contains a comma, llama-server would split it: {bad[0]}")
    return ["--lora", ",".join(paths), "--lora-init-without-apply"]


def to_load(adapters, requested):
    """The adapters a load brings: only the one the request names, none for a plain request (owner 2026-12-10: all
    fitting adapters at once ran the card out of memory). Switching to another adapter later reloads the model."""
    return [a for a in adapters if a.name == requested] if requested else []
