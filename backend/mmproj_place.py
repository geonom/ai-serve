"""Where a model's picture part (mmproj) runs: on the card with the model, or on the processor when only that makes
the model fit the card (pure rule, tests tests/unit/test_mmproj_place.py).

Measured need 2026-12-27: Muse Glimmer 1.5 30B as the 3-bit GSQ-RCO IQ3_S (13.4 GB) with its 2.1 GB picture part
needs ~16.0 GB on the RTX 4060 Ti (16.0 GB) whatever the context -- refused; without the picture part on the card
it fits with room for a page's context. llama.cpp runs the picture part on the processor with --no-mmproj-offload:
a picture is encoded once per request, the text stays on the card."""
from __future__ import annotations

# what a card keeps for itself (CUDA context, fragmentation) beyond what the manager counts
MARGIN_MB = 400


def on_cpu(card_total_mb: float, need_mb: float, mmproj_mb: float, margin_mb: float = MARGIN_MB) -> bool:
    """True when the model with its picture part does not fit the card at all, but without it does."""
    if not card_total_mb or not mmproj_mb or need_mb <= 0:
        return False
    room = card_total_mb - margin_mb
    return need_mb > room and need_mb - mmproj_mb <= room
