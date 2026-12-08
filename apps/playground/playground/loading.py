"""What the pages may learn about plugins loading a model -- pure rules, no I/O (tests tests/test_loading.py).

A long step (a model download, a first load) used to show only "… is transcribing" with no sign of life
(owner's Mac test, 2026-12-08). ai-serve's GET /api/plugins carries each plugin's own status, and a plugin that is
downloading or loading a model reports it there as `status.loading` = {what, done_mb, total_mb, since_s, message}.
That whole status also holds workers, PIDs, facts with paths -- nothing a visitor needs. So /api/plugins is not
forwarded; GET /sw/loading answers with summary(): id, name, capability names, running, and a checked copy of
`loading` (known fields only, numbers ≥ 0, texts cut)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

_TEXT = {"what": 200, "message": 300}
_NUMBERS = ("done_mb", "total_mb", "since_s")


def _number(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or v != v or v == float("inf"):
        return None
    return float(v)


def _loading(status: Any) -> Optional[Dict[str, Any]]:
    raw = status.get("loading") if isinstance(status, dict) else None
    if not isinstance(raw, dict):
        return None
    out: Dict[str, Any] = {k: (raw.get(k)[:n] if isinstance(raw.get(k), str) else "") for k, n in _TEXT.items()}
    out.update({k: _number(raw.get(k)) for k in _NUMBERS})
    return out


def summary(data: Any) -> Dict[str, List[Dict[str, Any]]]:
    plugins = data.get("plugins") if isinstance(data, dict) else None
    out: List[Dict[str, Any]] = []
    for p in plugins if isinstance(plugins, list) else []:
        if not isinstance(p, dict) or not isinstance(p.get("id"), str):
            continue
        caps = p.get("capabilities")
        out.append({"id": p["id"][:100], "name": str(p.get("name") or p["id"])[:100],
                    "capabilities": sorted(k for k in caps if isinstance(k, str)) if isinstance(caps, dict) else [],
                    "running": p.get("running") is True, "loading": _loading(p.get("status"))})
    return {"plugins": out}
