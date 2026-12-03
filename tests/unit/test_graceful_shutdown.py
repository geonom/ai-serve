"""A restart (touch restart.flag) must not wait without end for open connections (2026-12-03: a dashboard tab's
streams kept the old gateway in 'Waiting for connections to close' for ~4 min, taking no new requests)."""
import ast
from pathlib import Path

import uvicorn

MAIN = Path(__file__).resolve().parents[2] / "backend" / "main.py"


def test_uvicorn_run_has_a_shutdown_limit():
    tree = ast.parse(MAIN.read_text())
    runs = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "run"
            and getattr(n.func.value, "id", "") == "uvicorn"]
    assert runs and all(any(k.arg == "timeout_graceful_shutdown" for k in r.keywords) for r in runs)


def test_this_uvicorn_knows_the_setting():
    import inspect
    assert "timeout_graceful_shutdown" in inspect.signature(uvicorn.Config).parameters
