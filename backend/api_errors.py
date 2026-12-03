"""OpenAI's error object next to FastAPI's `detail` on /v1 (owner 2026-12-03, docs/contracts/v1.md) -- pure; the
handlers are registered in backend/main.py, tests tests/unit/test_v1_contract.py.

OpenAI client libraries read body["error"]["message"] (and pick their exception class by status); the gateway's own
clients read `detail`. Both stay: `error` is an addition. /api and /public/v1 keep their own forms."""
from typing import Any, Dict, List

_TYPES = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 429: "rate_limit_error"}


def error_type(status: int) -> str:
    if status >= 500:
        return "server_error"
    return _TYPES.get(status, "invalid_request_error")


def _message(detail: Any) -> str:
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):        # FastAPI's validation problems: "body.model: Field required; ..."
        parts: List[str] = []
        for p in detail:
            if isinstance(p, dict):
                loc = ".".join(str(x) for x in p.get("loc") or [])
                parts.append(f"{loc}: {p.get('msg')}" if loc else str(p.get("msg")))
            else:
                parts.append(str(p))
        return "; ".join(parts)
    return str(detail)


def error_object(status: int, detail: Any) -> Dict[str, Any]:
    return {"message": _message(detail), "type": error_type(status), "param": None, "code": None}


def wants_error_object(path: str) -> bool:
    return path.startswith("/v1/")
