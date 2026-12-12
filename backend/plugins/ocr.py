"""Text recognition from `ocr` plugins (docs/plugins.md; owner 2026-12-12: a CPU way for machines without a GPU, first
plugin ai-serve-ocr = RapidOCR, ~0.5 s per page on a Ryzen 5 5600X; NuExtract on the CPU takes far longer).

/api/ocr picks its engine with `choose()` (pure): "model" = NuExtract through llama.cpp (any mode, needs the model),
"text" = an ocr plugin (plain text only: modes content and markdown -- no fields, no layout as Markdown). Without a
choice ("auto"): text when there is no GPU and a plugin is there, else the model as before. Images pass through,
never stored or logged. Tests: tests/unit/test_ocr_plugins.py."""
from __future__ import annotations

from typing import Any, List, Optional

import httpx

from backend.plugins import registry

ENGINES = ("auto", "text", "model")
TEXT_MODES = ("content", "markdown")
RECOGNIZE_TIMEOUT_S = 300.0            # a first call loads the engine; a long PDF is many pages
MAX_PAGE_TEXT = 200_000


class OcrError(ValueError):
    pass


def choose(engine: Optional[str], mode: str, gpu: bool, plugin: bool) -> str:
    engine = (engine or "auto").strip().lower()
    if engine not in ENGINES:
        raise OcrError("engine: auto, text or model")
    if engine == "text":
        if mode not in TEXT_MODES:
            raise OcrError(f"engine text gives plain text only (modes {', '.join(TEXT_MODES)}); for mode {mode!r} "
                           "use engine model")
        if not plugin:
            raise OcrError("engine text needs a text recognition plugin -- install it under Apps & Services, Plugins")
        return "text"
    if engine == "model":
        return "model"
    return "text" if mode in TEXT_MODES and plugin and not gpu else "model"


def normalize_pages(raw: Any, expected: int) -> List[str]:
    """A plugin's answer: one text per page image, in order."""
    pages = raw.get("pages") if isinstance(raw, dict) else None
    if not isinstance(pages, list) or len(pages) != expected:
        raise OcrError(f"the plugin answered {len(pages) if isinstance(pages, list) else 'no'} pages for {expected}")
    out = []
    for p in pages:
        text = p.get("text") if isinstance(p, dict) else None
        if not isinstance(text, str):
            raise OcrError("the plugin answered a page without text")
        out.append(text[:MAX_PAGE_TEXT])
    return out


def plugins() -> List[registry.Plugin]:
    return registry.providers("ocr")


async def accelerator() -> bool:
    """A GPU (NVIDIA/AMD, or a Mac's Metal) the model can run on."""
    from backend.model_manager import fetch_gpu_status
    try:
        return bool((await fetch_gpu_status()).get("gpus"))
    except Exception:          # noqa: BLE001 -- unknown: keep the old way
        return True


async def recognize(images_base64: List[str]) -> List[str]:
    """The first ocr plugin reads every page image; one text per page."""
    found = plugins()
    if not found:
        raise OcrError("no text recognition plugin")
    p = found[0]
    if not await registry.ensure_running(p, 60.0):
        raise OcrError(f"{p.id} doesn't start")
    try:
        r = await registry.call(p, "recognize", method="POST", json={"images_base64": images_base64}, timeout=RECOGNIZE_TIMEOUT_S)
    except httpx.HTTPError as e:
        raise OcrError(f"{p.id}: {type(e).__name__}") from None
    if r.status_code != 200:
        raise OcrError(f"{p.id} answered {r.status_code}")
    try:
        return normalize_pages(r.json(), len(images_base64))
    except ValueError as e:
        raise OcrError(f"{p.id}: {e}") from None
