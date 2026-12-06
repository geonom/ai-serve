"""A model split into several files (llama.cpp's `<stem>-NNNNN-of-MMMMM.gguf`): which files belong together.

llama-server is given the first part and opens the others itself, so everything that turns a model path into a size
or a VRAM need has to count all parts (2026-12-05: Qwen4-35B-A3B in two parts, 24.7 + 11.5 GB, was reserved as
28.7 GB). The naming rule is the downloads' (`backend/hf_models._SPLIT_RE`). `part_names()` is pure; `split_parts()`
and `total_size()` look at the folder. Tests: tests/unit/test_gguf_split.py."""
import os
from typing import Iterable, List

from backend.hf_models import _SPLIT_RE


def part_names(name: str, siblings: Iterable[str]) -> List[str]:
    """The parts of `name`'s model among the file names of its folder, in order. Any part may be given. Only names
    with exactly the same stem and the same total count; a missing part is simply not in the answer. A file that
    is not a part of a split model: just itself."""
    m = _SPLIT_RE.match(name)
    if not m:
        return [name]
    found = {}
    for other in siblings:
        o = _SPLIT_RE.match(other)
        if o and o["stem"] == m["stem"] and o["total"] == m["total"] and 1 <= int(o["n"]) <= int(o["total"]):
            found.setdefault(int(o["n"]), other)
    return [found[n] for n in sorted(found)]


def split_parts(path: str) -> List[str]:
    """Paths of all existing parts of the model at `path` (same folder), in order; `[path]` for a single file or
    when the folder can't be read."""
    folder, name = os.path.split(path)
    if not _SPLIT_RE.match(name):
        return [path]
    try:
        siblings = sorted(os.listdir(folder or "."))
    except OSError:
        return [path]
    return [os.path.join(folder, n) for n in part_names(name, siblings)
            if os.path.isfile(os.path.join(folder, n))]


def total_size(path: str) -> int:
    """Bytes of the model on disk, all parts together (0 when nothing is there)."""
    total = 0
    for part in split_parts(path):
        try:
            total += os.path.getsize(part)
        except OSError:
            pass
    return total
