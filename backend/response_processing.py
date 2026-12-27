import os
import json
import re
import struct
from typing import Any, Dict, Optional, Tuple


# Matches the secondary-shard naming convention: model-00002-of-00005.gguf etc.
_MULTIPART_SHARD_RE = re.compile(r'-(\d{5})-of-\d{5}\.gguf$', re.IGNORECASE)


def is_loadable_gguf(name: str) -> bool:
    """Return True for standalone GGUFs and for the first shard of multi-part files."""
    m = _MULTIPART_SHARD_RE.search(name)
    return (not m) or m.group(1) == "00001"


DRAFT_PREFIXES = ("mtp-", "dflash-")


def is_draft_head(name: str) -> bool:
    """Return True for draft files that pair with a main model by name: MTP (multi-token-prediction) heads, e.g.
    mtp-gemma-4-12b-it.gguf, and DFlash block drafters, e.g. dflash-Nemotron-3.5-Bolt-E4B.gguf."""
    return name.lower().startswith(DRAFT_PREFIXES)


def draft_flags(draft_path: str) -> list:
    """llama-server flags for a paired draft file. A DFlash drafter guesses a block of tokens at once (block size 8)
    and is tiny (~0.7 GB) -- NVIDIA's model card for Nemotron 3.5 Bolt runs it with up to 7 drafted tokens, fully
    on the GPU."""
    if os.path.basename(draft_path).lower().startswith("dflash-"):
        return ["-md", draft_path, "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "--spec-draft-ngl", "all"]
    return ["-md", draft_path, "--spec-type", "draft-mtp"]


_GGUF_INT_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
_GGUF_FLOAT_FMT = {6: "<f", 12: "<d"}
# Byte width of every fixed-size KV/array-element type (everything except string=8 and
# array=9, which are variable-length and need their own skip logic).
_GGUF_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_gguf_string(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int):
    if vtype in _GGUF_INT_FMT:
        fmt = _GGUF_INT_FMT[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype in _GGUF_FLOAT_FMT:
        fmt = _GGUF_FLOAT_FMT[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 7:  # bool
        return struct.unpack("<B", f.read(1))[0] != 0
    if vtype == 8:  # string
        return _read_gguf_string(f)
    if vtype == 9:  # array
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"unknown GGUF value type {vtype}")


def _skip_gguf_array(f, elem_type: int, count: int) -> None:
    """Advance past an array's body without materializing its elements. Fixed-size
    element arrays skip in a single seek; string-element arrays (e.g. a 260k-entry
    tokenizer vocab) still need one length-read per element — GGUF has no upfront
    total-byte-length for those — but never decode or allocate the string content.
    """
    if elem_type in _GGUF_FIXED_SIZE:
        f.seek(count * _GGUF_FIXED_SIZE[elem_type], 1)
    elif elem_type == 8:
        for _ in range(count):
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
    elif elem_type == 9:  # nested arrays — unused in practice, but handle defensively
        for _ in range(count):
            nested_type = struct.unpack("<I", f.read(4))[0]
            nested_count = struct.unpack("<Q", f.read(8))[0]
            _skip_gguf_array(f, nested_type, nested_count)
    else:
        raise ValueError(f"unknown GGUF array element type {elem_type}")


def _skip_gguf_value(f, vtype: int) -> None:
    """Like _read_gguf_value, but discards the value instead of materializing it —
    used by the metadata scanners below, which only care about a couple of keys and
    would otherwise waste most of their time fully decoding huge, irrelevant tokenizer
    vocab arrays just to skip past them.
    """
    if vtype in _GGUF_FIXED_SIZE:
        f.seek(_GGUF_FIXED_SIZE[vtype], 1)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        _skip_gguf_array(f, elem_type, count)
    else:
        raise ValueError(f"unknown GGUF value type {vtype}")


def gguf_has_bundled_mtp(path: str) -> bool:
    """Detect MTP/nextn tensors bundled directly into a model's own GGUF (as opposed
    to split into a separate mtp-*.gguf draft head), by checking the metadata for a
    truthy '<arch>.nextn_predict_layers' key. Only reads the header/KV section, never
    tensor data, and skips (rather than decodes) every other value — including any
    multi-hundred-thousand-entry tokenizer vocab array — so this is cheap even for
    multi-GB files with large vocabularies.
    """
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return False
            f.read(4)  # version, unused
            f.read(8)  # tensor_count, unused
            n_kv = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n_kv):
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if key.endswith(".nextn_predict_layers") and vtype in _GGUF_INT_FMT:
                    value = _read_gguf_value(f, vtype)
                    if value > 0:
                        return True
                else:
                    _skip_gguf_value(f, vtype)
    except Exception:
        return False
    return False


def gguf_tensor_sizes(path: str) -> Optional[list]:
    """[(tensor name, bytes)] from a GGUF's tensor table, in file order -- what -ngl / --n-cpu-moe leave in RAM is
    counted from this (backend/gpu_share.py). Sizes come from the data offsets (padded to `general.alignment`,
    default 32), so no quant type's block size has to be known. Reads the header only; None if unreadable."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)  # version
            n_tensors = struct.unpack("<Q", f.read(8))[0]
            n_kv = struct.unpack("<Q", f.read(8))[0]
            alignment = 32
            for _ in range(n_kv):
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if key == "general.alignment" and vtype in _GGUF_INT_FMT:
                    alignment = int(_read_gguf_value(f, vtype)) or 32
                else:
                    _skip_gguf_value(f, vtype)
            entries = []
            for _ in range(n_tensors):
                name = _read_gguf_string(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                f.seek(8 * n_dims + 4, 1)  # dims, type
                entries.append((name, struct.unpack("<Q", f.read(8))[0]))
            data_start = -(-f.tell() // alignment) * alignment
            data_len = os.path.getsize(path) - data_start
    except Exception:
        return None
    if not entries:
        return None
    ends = sorted(off for _, off in entries)[1:] + [data_len]
    next_off = dict(zip(sorted(off for _, off in entries), ends))
    return [(name, next_off[off] - off) for name, off in entries]


def gguf_has_bundled_vision(path: str) -> bool:
    """Detect a vision encoder bundled directly into a model's own GGUF (as opposed to a
    separate mmproj sidecar file), by checking the metadata for any '<arch>.vision.*' or
    'clip.vision.*' key. Newer natively-multimodal architectures can ship this way, in
    which case no --mmproj flag is needed at all. Never needs the values themselves, so
    every one is skipped rather than decoded — cheap even for multi-GB files.
    """
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return False
            f.read(4)  # version, unused
            f.read(8)  # tensor_count, unused
            n_kv = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n_kv):
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if ".vision." in key.lower():
                    return True
                _skip_gguf_value(f, vtype)
    except Exception:
        return False
    return False


def gguf_context_length(path: str) -> Optional[int]:
    """Read a GGUF model's trained context length (the '<arch>.context_length' metadata
    key -- e.g. 'qwen3.context_length', 'llama.context_length') without loading tensor
    data. Same single-pass skip-everything-else approach as gguf_has_bundled_mtp/vision
    above. Returns None if the key is missing or the file isn't a valid GGUF -- some
    architectures may name it differently, and callers should treat that as 'unknown',
    not an error.
    """
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)  # version, unused
            f.read(8)  # tensor_count, unused
            n_kv = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n_kv):
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                if key.endswith(".context_length") and vtype in _GGUF_INT_FMT:
                    return _read_gguf_value(f, vtype)
                _skip_gguf_value(f, vtype)
    except Exception:
        return None
    return None


_HEADER_MAX_ARRAY_PREVIEW = 10
_HEADER_MAX_STRING_LEN = 4000


def _summarize_header_value(value: Any) -> Any:
    """Truncate huge scalar strings (e.g. a long chat template) so the response stays
    readable and small. Arrays are already source-truncated by _read_gguf_array_preview
    below — this only ever sees the (small) preview list, not the full array.
    """
    if isinstance(value, list):
        return [_summarize_header_value(v) for v in value]
    if isinstance(value, str) and len(value) > _HEADER_MAX_STRING_LEN:
        return f"{value[:_HEADER_MAX_STRING_LEN]}... [truncated, {len(value)} chars total]"
    return value


def _read_gguf_array_preview(f, elem_type: int, count: int, max_preview: int) -> Any:
    """Decode only the first max_preview elements of an array and skip the rest without
    materializing them — avoids fully decoding e.g. a 260k-entry tokenizer vocab just to
    display the first 10 of it.
    """
    n_preview = min(count, max_preview)
    preview = [_summarize_header_value(_read_gguf_value(f, elem_type)) for _ in range(n_preview)]
    if count > n_preview:
        _skip_gguf_array(f, elem_type, count - n_preview)
        return {"_type": "array", "length": count, "preview": preview}
    return preview


def read_gguf_header(path: str, full_keys: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """Read a GGUF file's full KV metadata header — architecture, context length,
    quantization params, rope/vision/MTP config, chat template, etc. Header-only read,
    never touches tensor data. Large arrays (e.g. the tokenizer vocab) are decoded only
    up to their preview length and skipped past otherwise, so this stays cheap even for
    multi-GB files with large vocabularies. `full_keys` are kept whole (e.g. the chat template, which the
    model catalog searches for a thinking switch).
    """
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (bad magic: {magic!r})")
        version = struct.unpack("<I", f.read(4))[0]
        tensor_count = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        metadata: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if vtype == 9:
                elem_type = struct.unpack("<I", f.read(4))[0]
                count = struct.unpack("<Q", f.read(8))[0]
                metadata[key] = _read_gguf_array_preview(f, elem_type, count, _HEADER_MAX_ARRAY_PREVIEW)
            else:
                value = _read_gguf_value(f, vtype)
                metadata[key] = value if key in full_keys else _summarize_header_value(value)
    return {
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": n_kv,
        "metadata": metadata,
    }


# MB of VRAM per 1000 tokens of context for architectures the plain formula does not describe: most layers of
# Gemma 4 keep only a sliding window, and the Qwen3.5 / Qwen4 families take far less than layers x heads suggests.
# Measured 2026-12-05 on llama.cpp b12818 / b13004 with contexts from 1.7k to 129k tokens (measured, and what the
# formula would say): gemma-4-E4B 18 (172), gemma-4-12b 18 (715), gemma-4-26B 21 (455), Qwen3.5-4B 32 (125),
# Qwen4-35B-A3B 29 (80). For plain transformers the formula is right: MiniCPM5-2B 42 (41), Qwen3-0.6B 111 (109).
# The figures below leave room above what was measured; an architecture not listed is computed by the formula.
_KV_MB_PER_1K = {"gemma4": 28.0, "qwen35": 44.0, "qwen4exp": 40.0}
_KV_BASE_MB = 1024          # compute buffers and what else a loaded model needs beside its weights


def kv_mb_per_1k_tokens(metadata: Dict[str, Any]) -> Optional[float]:
    """MB of KV cache per 1000 tokens of context from a GGUF header's fields (f16 keys and values: per layer
    (key_length + value_length) x KV heads x 2 bytes) -- or the measured figure for an architecture that formula
    does not describe. None when the header lacks what is needed."""
    arch = metadata.get("general.architecture")
    if str(arch) in _KV_MB_PER_1K:
        return _KV_MB_PER_1K[str(arch)]
    try:
        layers = int(metadata[f"{arch}.block_count"])
        heads = metadata.get(f"{arch}.attention.head_count_kv") or metadata[f"{arch}.attention.head_count"]
        width = int(metadata[f"{arch}.embedding_length"])
        per_head = int(metadata.get(f"{arch}.attention.head_count") or 0) if not isinstance(
            metadata.get(f"{arch}.attention.head_count"), (list, tuple)) else 0
        key = int(metadata.get(f"{arch}.attention.key_length") or (width // per_head if per_head else 0))
        value = int(metadata.get(f"{arch}.attention.value_length") or key)
        if isinstance(heads, dict) and heads.get("preview"):        # an array the header reader cut short:
            seen = [int(h) for h in heads["preview"]]                # its beginning, repeated over the layers
            heads = [seen[i % len(seen)] for i in range(layers)]
        per_layer = [int(h) for h in heads] if isinstance(heads, (list, tuple)) else [int(heads)] * layers
        if not key or not per_layer:
            return None
        bytes_per_token = sum((key + value) * h * 2 for h in per_layer[:layers] + per_layer[-1:] * (layers - len(per_layer)))
    except (KeyError, TypeError, ValueError):
        return None
    return bytes_per_token * 1000 / (1024 * 1024)


def _kv_steps_mb(ctx_size: int) -> int:
    """The estimate without a readable header: steps by context size alone (assumes typical 7-34B depth)."""
    if ctx_size <= 4096:
        return 1024
    elif ctx_size <= 8192:
        return 2048
    elif ctx_size <= 16384:
        return 3072
    elif ctx_size <= 32768:
        return 5120
    elif ctx_size <= 65536:
        return 9216
    else:
        return 14336


def estimate_kv_overhead_mb(ctx_size: int, model_path: Optional[str] = None) -> int:
    """VRAM a context of this size needs beside the model's weights. With the model's file: from its header
    (layers, KV heads, key and value length), or what its architecture was measured to take; the steps by
    context size alone were up to three times too high for long contexts (Gemma 4 E4B at 93k: 18 GB asked for,
    6.5 GB taken) and refused loads that fit. Without a readable header: those steps."""
    if model_path:
        try:
            keys = read_gguf_header(model_path).get("metadata") or {}
            arch = keys.get("general.architecture")
            full = read_gguf_header(model_path, full_keys=(f"{arch}.attention.head_count_kv",)).get("metadata") or {}
            per_1k = kv_mb_per_1k_tokens(full)
        except Exception:
            per_1k = None
        if per_1k is not None:
            # a measured figure (_KV_MB_PER_1K: Gemma 4 ...) already has its windows in it -- only the header formula
            # counts every layer at full length
            measured = str(full.get("general.architecture")) in _KV_MB_PER_1K
            split = None if measured else _window_split(full)
            if split:
                full_1k, windowed_1k, window = split
                # windowed layers hold at most their window -- times the 4 slots a chat model may run with
                return int(_KV_BASE_MB + (full_1k * ctx_size + windowed_1k * min(ctx_size, window * 4)) / 1000)
            return int(_KV_BASE_MB + per_1k * ctx_size / 1000)
    return _kv_steps_mb(ctx_size)


def _window_split(metadata: Dict[str, Any]) -> Optional[tuple]:
    """(MB per 1000 tokens of the layers holding the whole context, MB per 1000 tokens of the windowed layers, the
    window) from a header that says which layers are windowed: `<arch>.attention.sliding_window` + a per-layer bool
    `sliding_window_pattern` (True = windowed; Muse Glimmer 1.5: three windowed, one full, 2026-12-19). Each layer
    counted with its own KV heads (LFM3: short-conv layers have none). None: every layer counted fully."""
    arch = metadata.get("general.architecture")

    def per_layer(value, layers):
        if isinstance(value, dict) and value.get("preview"):       # an array the header reader cut short:
            seen = list(value["preview"])                           # its beginning, repeated over the layers
            return [seen[i % len(seen)] for i in range(layers)]
        return list(value) if isinstance(value, (list, tuple)) else [value] * layers
    try:
        window = int(metadata.get(f"{arch}.attention.sliding_window") or 0)
        layers = int(metadata[f"{arch}.block_count"])
        pattern = per_layer(metadata.get(f"{arch}.attention.sliding_window_pattern"), layers)
        if window <= 0 or not all(isinstance(x, bool) for x in pattern):
            return None
        heads = per_layer(metadata.get(f"{arch}.attention.head_count_kv") or metadata[f"{arch}.attention.head_count"],
                          layers)
        key = int(metadata[f"{arch}.attention.key_length"])
        value = int(metadata.get(f"{arch}.attention.value_length") or key)
        mb = lambda h: (key + value) * int(h) * 2 * 1000 / (1024 * 1024)
        full = sum(mb(h) for h, w in zip(heads, pattern) if not w)
        windowed = sum(mb(h) for h, w in zip(heads, pattern) if w)
        return full, windowed, window
    except (KeyError, TypeError, ValueError):
        return None


# Matches <think>, <thinking>, <THOUGHT_PROCESS> (and closing tags) case-insensitively.
_THINK_TAG_RE = re.compile(
    r'<(think|thinking|thought_process)>(.*?)</\1>',
    re.DOTALL | re.IGNORECASE,
)


def extract_thinking(text: str) -> tuple:
    """Return (first_thinking_block_text, text_with_all_thinking_tags_removed)."""
    match = _THINK_TAG_RE.search(text)
    thinking = match.group(2).strip() if match else ""
    return thinking, _THINK_TAG_RE.sub("", text).strip()


def strip_thinking_tags(text: str) -> str:
    return _THINK_TAG_RE.sub("", text).strip()


def structured_output(response_format: Optional[Any]) -> tuple:
    """What a chat's response_format asks for: (what to send upstream, schema to check against, must be JSON).

    OpenAI's forms: {"type": "text"} = plain text; {"type": "json_object"} = JSON mode, any JSON; {"type":
    "json_schema", "json_schema": {"schema": ...}} = that schema. Anything else is ai-serve's own bare JSON schema.
    (2026-12-10: json_object used to be taken for a schema and every answer failed with 422.)"""
    if not response_format or not isinstance(response_format, dict):
        return None, None, False
    kind = response_format.get("type")
    if kind == "text":
        return None, None, False
    if kind == "json_object":
        return {"type": "json_object"}, None, True
    schema = (response_format.get("json_schema") or {}).get("schema") if kind == "json_schema" else response_format
    return ({"type": "json_schema", "json_schema": {"name": "structured_schema", "strict": True, "schema": schema}},
            schema, True)


def process_completion_response(
    message: Dict[str, Any],
    thinking: Optional[bool],
    response_format: Optional[Any] = None,
    finish_reason: Optional[str] = None,
) -> tuple:
    """Process a llama-server chat completion message.

    Returns (raw_content, reasoning, parsed_data).
    Raises ValueError or jsonschema.ValidationError on schema validation failure
    so the caller can retry or surface the error.
    """
    raw_content = message.get("content") or ""
    reasoning = message.get("reasoning_content", "") or message.get("thought", "") or ""

    if thinking is False:
        raw_content = strip_thinking_tags(raw_content)
    else:
        embedded_thinking, raw_content = extract_thinking(raw_content)
        if embedded_thinking and not reasoning:
            reasoning = embedded_thinking

    # Some models (confirmed live: gemma-4-12b-it, any quant) route their ENTIRE output
    # through reasoning_content while the model is still inside its think block, leaving
    # content genuinely empty -- llama-server itself does this correctly. That's only safe
    # to promote into raw_content when generation actually finished cleanly (finish_reason
    # == "stop"): the model reached its own end-of-turn and, for whichever reason, never
    # populated a separate content field, so reasoning_content IS the real answer. When
    # generation was cut short by the token budget (finish_reason == "length") or anything
    # else non-terminal, content is empty because the model was still MID-THOUGHT, not
    # because it routes output through reasoning_content by design -- promoting that
    # unfinished scratchpad into raw_content silently hands the caller a garbled "answer"
    # that's actually just an incomplete internal monologue (confirmed live: gemma-4-12b-it
    # via this gateway returned the exact same truncated English fact-extraction/planning
    # text duplicated into BOTH content and reasoning_content, while the same request sent
    # directly to llama-server correctly left content empty). Only "stop" is safe here --
    # not just "not length", since other finish_reasons (tool_calls, content_filter, etc.)
    # have the same "still incomplete, don't fabricate a final answer" problem.
    if not raw_content and reasoning and finish_reason == "stop":
        raw_content = reasoning
        if thinking is False:
            reasoning = ""

    parsed_data = None
    _, schema_data, wants_json = structured_output(response_format)
    if wants_json:
        json_str = raw_content.strip()
        if json_str.startswith("```"):
            lines = json_str.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].startswith("```"):
                lines = lines[:-1]
            json_str = "\n".join(lines).strip()
        parsed_data = json.loads(json_str)
        if schema_data is not None:
            import jsonschema
            jsonschema.validate(instance=parsed_data, schema=schema_data)

    return raw_content, reasoning, parsed_data
