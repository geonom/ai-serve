"""How much of a model lands in VRAM when part of it stays in RAM (/api/start's `n_gpu_layers` / `n_cpu_moe`).

llama.cpp keeps the first layers on the CPU for -ngl N (it offloads the last N) and, for --n-cpu-moe N, the routed
experts (blk.<i>.ffn_{up,down,gate,gate_up}_exps) of the first N layers; shared experts (_shexp), attention and
norms stay on the GPU. Tensors outside the layers (embeddings, output) are counted as VRAM: slightly too much is the
safe side for a reservation. Tests: tests/unit/test_moe_offload.py."""
import os
import re
from typing import List, Optional, Tuple

from backend.gguf_split import split_parts, total_size
from backend.response_processing import estimate_kv_overhead_mb, gguf_tensor_sizes

_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(up|down|gate|gate_up)_(ch)?exps\b")
# Lookup tables llama.cpp keeps in RAM whatever is offloaded (measured 2026-12-05, Qwen4-35B-A3B on b13004: its
# 10.7 GB per-layer token table took no VRAM -- 5 GB on the card with every expert in RAM, 14.8 GB with 21 of 41
# expert layers on it).
_RAM_TABLES = ("per_layer_token_embd.weight",)


def resident_fraction(tensors: List[Tuple[str, int]], n_gpu_layers: int, n_cpu_moe: Optional[int]) -> float:
    """Share of the tensor bytes that llama.cpp puts in VRAM (1.0 = everything)."""
    total = sum(b for _, b in tensors)
    if not total:
        return 1.0
    layers = [int(m.group(1)) for m in (_LAYER_RE.match(n) for n, _ in tensors) if m]
    n_layer = max(layers) + 1 if layers else 0
    first_gpu_layer = n_layer - n_gpu_layers if 0 <= n_gpu_layers < n_layer else 0
    cpu = 0
    for name, size in tensors:
        layer = _LAYER_RE.match(name)
        if not layer:
            if name in _RAM_TABLES:
                cpu += size
            continue
        i = int(layer.group(1))
        if i < first_gpu_layer or (n_cpu_moe and i < n_cpu_moe and _EXPERT_RE.match(name)):
            cpu += size
    return (total - cpu) / total


def model_tensors(model_path: str) -> List[Tuple[str, int]]:
    """The tensor tables of all parts of a (split) model as one list -- layer numbers are global, so a later part's
    tensors follow the same rules. A part whose table can't be read counts whole as VRAM (the safe side); [] when no
    part is readable."""
    out: List[Tuple[str, int]] = []
    readable = False
    for part in split_parts(model_path):
        tensors = gguf_tensor_sizes(part)
        if tensors:
            readable = True
            out += tensors
        elif os.path.exists(part):
            out.append(("", os.path.getsize(part)))
    return out if readable else []


def ram_tables_mb(model_path: str) -> float:
    """MB of the model's file(s) that never land in VRAM: the tables llama.cpp keeps in RAM (0 for most models)."""
    tensors = model_tensors(model_path)
    if not tensors or not any(name in _RAM_TABLES for name, _ in tensors):
        return 0.0
    return (total_size(model_path) / (1024 * 1024)) * (1.0 - resident_fraction(tensors, -1, None))


def vram_size_mb(model_path: str) -> float:
    """The model's size as far as it can land in VRAM at all: all parts, minus the tables that stay in RAM."""
    return total_size(model_path) / (1024 * 1024) - ram_tables_mb(model_path)


def start_need(model_path: str, ctx_size: int, n_gpu_layers: int, n_cpu_moe: Optional[int]) -> Tuple[int, str]:
    """(MB to reserve, the GPU manager's purpose key). A full load keeps its old key, so learned peaks still apply;
    a partial one gets its own (`+cmoe<N>`, `+ngl<N>`) -- a full load's peak would refuse it again."""
    size_mb = total_size(model_path) / (1024 * 1024)      # all parts of a split model
    purpose = f"llm:{os.path.basename(model_path)}@{ctx_size}"
    partial_ngl = n_gpu_layers is not None and n_gpu_layers >= 0
    tensors = model_tensors(model_path)
    if tensors and (n_cpu_moe or partial_ngl or any(name in _RAM_TABLES for name, _ in tensors)):
        size_mb *= resident_fraction(tensors, n_gpu_layers if partial_ngl else -1, n_cpu_moe)
    if n_cpu_moe or partial_ngl:
        if n_cpu_moe:
            purpose += f"+cmoe{n_cpu_moe}"
        if partial_ngl:
            purpose += f"+ngl{n_gpu_layers}"
    return int(size_mb + estimate_kv_overhead_mb(ctx_size, model_path)), purpose
