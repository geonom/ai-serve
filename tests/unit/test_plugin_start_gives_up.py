"""Starting a plugin on demand (registry.ensure_running): a start script that ends at once (e.g. ai-serve-mail before
its setup.sh: "Run ./setup.sh first.") ends the wait at once -- found live 2026-12-11: GET /v1/tools waited the full
60 s for it on every catalog refresh."""
import asyncio
import time
from pathlib import Path

from backend.plugins import registry
from backend.plugins.contracts import parse_provides
from backend.services.domain import ServiceManifest

REAL_ENSURE_RUNNING = registry.ensure_running          # conftest swaps it for "never starts" once tests run


class ExitedAtOnce:
    returncode = 1

    def poll(self):
        return 1


class StillStarting:
    returncode = None

    def poll(self):
        return None


def _plugin():
    m = ServiceManifest(id="mail", name="mail", description="d", project_dir=Path("/x"), command=("./run.sh",),
                        env={}, port=18101, bind="127.0.0.1", match=("x",), identity="none", ui=False,
                        provides=parse_provides({"tools": {"mcp": "/mcp"}}))
    return registry.Plugin(id="mail", name="mail", port=18101, provision=None, manifest=m)


def _setup(monkeypatch, proc):
    from backend.routers import services as svc
    from backend.services import domain, runtime

    async def never(p):
        return False

    monkeypatch.setattr(registry, "running", never)
    monkeypatch.setattr(registry, "set_up", lambda p: True)
    monkeypatch.setattr(runtime, "snapshot", lambda: [])
    monkeypatch.setattr(domain, "plan_start", lambda manifest, procs: object())
    monkeypatch.setattr(runtime, "launch", lambda plan, log: proc)
    monkeypatch.setattr(svc, "_log_path", lambda pid: "/dev/null")


def test_a_start_script_that_ends_at_once_ends_the_wait(monkeypatch):
    _setup(monkeypatch, ExitedAtOnce())
    t0 = time.monotonic()
    assert asyncio.run(REAL_ENSURE_RUNNING(_plugin(), 30.0)) is False
    assert time.monotonic() - t0 < 3


class BackgroundedItsServer:
    returncode = 0

    def poll(self):
        return 0


def test_a_slow_start_is_still_waited_for(monkeypatch):
    _setup(monkeypatch, StillStarting())
    t0 = time.monotonic()
    assert asyncio.run(REAL_ENSURE_RUNNING(_plugin(), 1.5)) is False
    assert time.monotonic() - t0 >= 1.4


def test_a_script_ending_well_is_still_waited_for(monkeypatch):
    _setup(monkeypatch, BackgroundedItsServer())
    t0 = time.monotonic()
    assert asyncio.run(REAL_ENSURE_RUNNING(_plugin(), 1.5)) is False
    assert time.monotonic() - t0 >= 1.4
