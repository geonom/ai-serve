"""Read-only service views share one process snapshot for a moment (2026-11-03: the overview polls each app's
status ~50x a minute, every call walked all ~680 processes -- the gateway ran at 200-240 % CPU and /api/version
once took over 5 s). Start/stop keep taking a fresh one."""
import threading
import time

import pytest

from backend.services import runtime


@pytest.fixture(autouse=True)
def _forget_the_shared_snapshot():
    """The stand-in snapshots below must not stay shared with the next test file (test_services_api read them)."""
    yield
    runtime._recent.update(at=0.0, value=None)


def test_calls_within_the_age_share_one_snapshot(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime, "snapshot", lambda: calls.append(1) or [f"snap{len(calls)}"])
    runtime._recent.update(at=0.0, value=None)
    assert runtime.recent_snapshot(max_age=5) == ["snap1"]
    assert runtime.recent_snapshot(max_age=5) == ["snap1"]
    assert len(calls) == 1
    runtime._recent["at"] -= 10
    assert runtime.recent_snapshot(max_age=5) == ["snap2"]


def test_concurrent_callers_wait_for_one_walk(monkeypatch):
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.2)
        return ["x"]
    monkeypatch.setattr(runtime, "snapshot", slow)
    runtime._recent.update(at=0.0, value=None)
    out = []
    threads = [threading.Thread(target=lambda: out.append(runtime.recent_snapshot(max_age=5))) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and out == [["x"]] * 5


def test_a_flood_of_list_and_status_calls_builds_the_apps_once(monkeypatch, tmp_path):
    """2026-12-24 (owner: "Sowas darf ja nie dazu führen, dass der Gateway so leicht überlastet werden kann"): a stuck
    dashboard tab asked five times a second; each call walked every project folder and every process on the event
    loop. Now hundreds of parallel list/status calls share one build of the app list and one process snapshot, and
    the answers are the same as a single call's."""
    import asyncio
    import json

    import httpx
    from fastapi import FastAPI

    from backend import shared_view
    from backend.routers import services as svc
    from backend.services.domain import MANIFEST_NAME

    monkeypatch.setattr(shared_view, "ALWAYS_FRESH", False)
    d = tmp_path / "demo"
    d.mkdir()
    (d / "run.py").write_text("")
    (d / "run.py").chmod(0o755)
    (d / MANIFEST_NAME).write_text(json.dumps({"id": "demo", "name": "Demo", "description": "x",
                                               "command": ["./run.py"], "port": 18999, "match": ["run.py"]}))
    monkeypatch.setattr(svc, "SERVICES_FILE", str(tmp_path / "absent.json"))
    monkeypatch.setattr(svc, "SERVICE_ROOTS", [str(tmp_path)])
    registries, snapshots = [], []
    real = svc._registry
    monkeypatch.setattr(svc, "_registry", lambda: registries.append(1) or real())
    monkeypatch.setattr(runtime, "snapshot", lambda: snapshots.append(1) or [])
    svc.SERVICES.clear(); svc._services_answer.clear(); svc._status_answer.clear()
    app = FastAPI()
    app.include_router(svc.router)

    async def main():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            rs = await asyncio.gather(*([c.get("/api/services") for _ in range(150)]
                                        + [c.get("/api/services/demo/status") for _ in range(150)]))
            counts = (len(registries), len(snapshots))
            svc.services_changed()                 # what a start/stop does: the next read is built anew
            again = await c.get("/api/services")
            return rs, again, counts
    try:
        rs, again, counts = asyncio.run(main())
    finally:
        svc.SERVICES.clear(); svc._services_answer.clear(); svc._status_answer.clear()
    assert all(r.status_code == 200 for r in rs), {r.status_code: r.text[:300] for r in rs}
    assert {r.json()["services"][0]["status"] for r in rs[:150]} == {"stopped"}
    assert {r.json()["running"] for r in rs[150:]} == {False}
    assert counts == (1, 1)
    assert again.status_code == 200 and len(registries) == 2 and len(snapshots) == 2


def test_the_polled_read_endpoints_answer_from_shared_views():
    """The endpoints dashboards, the menu bar icon and apps poll must not build per request (2026-12-24): each answers
    through backend/shared_view.recent -- recognisable by its invalidate()."""
    from backend.routers import dashboard, gpu
    from backend.routers import services as svc
    for answer in (svc._services_answer, svc._status_answer, dashboard._status_answer, gpu._consumers_answer):
        assert callable(getattr(answer, "invalidate", None)), answer
