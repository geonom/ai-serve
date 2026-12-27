"""backend/shared_view.py: a read view that any number of callers share -- the number of builds is bounded by time,
never by how often it is asked (2026-12-24: one stuck dashboard tab polled an apps view five times a second; each call
rebuilt the app list and asked a plugin four times, and the gateway's loop ran 97 % busy)."""
import asyncio
import threading
import time

import pytest

from backend import shared_view
from backend.shared_view import View


@pytest.fixture(autouse=True)
def cached(monkeypatch):
    monkeypatch.setattr(shared_view, "ALWAYS_FRESH", False)


def counting(delay=0.0, fail=False):
    calls = []

    def build():
        calls.append(1)
        if delay:
            time.sleep(delay)
        if fail:
            raise RuntimeError("broken")
        return len(calls)
    return build, calls


def test_many_callers_one_build():
    build, calls = counting(delay=0.05)
    v = View(build, max_age=60)
    out = []
    threads = [threading.Thread(target=lambda: out.append(v.get())) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == [1] * 20 and len(calls) == 1


def test_a_flood_of_async_readers_builds_once():
    build, calls = counting(delay=0.05)
    v = View(build, max_age=60)

    async def main():
        return await asyncio.gather(*(v.aget() for _ in range(500)))
    assert set(asyncio.run(main())) == {1} and len(calls) == 1


def test_old_value_is_served_at_once_while_one_refresh_runs():
    build, calls = counting(delay=0.2)
    v = View(build, max_age=0.01)
    assert v.get() == 1
    time.sleep(0.02)
    t0 = time.monotonic()
    got = [v.get() for _ in range(50)]
    assert time.monotonic() - t0 < 0.1          # nobody waited for the refresh
    assert set(got) == {1}
    time.sleep(0.3)
    assert len(calls) == 2                       # one refresh for the fifty
    assert v.get() == 2


def test_builds_per_second_are_bounded_by_max_age_not_by_callers():
    build, calls = counting()
    v = View(build, max_age=0.1)
    end = time.monotonic() + 0.5
    while time.monotonic() < end:
        v.get()
    time.sleep(0.05)
    assert len(calls) <= 8                       # ~0.5 s / 0.1 s, plus the first


def test_after_invalidate_the_next_async_read_waits_for_a_new_build():
    build, calls = counting()
    v = View(build, max_age=60)

    async def main():
        a = await v.aget()
        v.invalidate()                           # an action changed something: the next read shows it
        b = await v.aget()
        c = await v.aget()
        return a, b, c
    assert asyncio.run(main()) == (1, 2, 2) and len(calls) == 2


def test_after_invalidate_a_sync_read_does_not_block_but_starts_the_refresh():
    build, calls = counting(delay=0.1)
    v = View(build, max_age=60)
    assert v.get() == 1
    v.invalidate()
    t0 = time.monotonic()
    assert v.get() == 1 and time.monotonic() - t0 < 0.05
    time.sleep(0.2)
    assert v.get() == 2


def test_a_failing_refresh_keeps_the_old_value_and_does_not_retry_in_a_loop():
    state = {"fail": False, "n": 0}

    def build():
        state["n"] += 1
        if state["fail"]:
            raise RuntimeError("broken")
        return "ok"
    v = View(build, max_age=0.05)
    assert v.get() == "ok"
    state["fail"] = True
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        assert v.get() == "ok"
    assert state["n"] <= 8


def test_without_any_value_the_error_reaches_the_caller():
    build, _ = counting(fail=True)
    v = View(build, max_age=60)
    with pytest.raises(RuntimeError):
        v.get()

    async def main():
        await v.aget()
    with pytest.raises(RuntimeError):
        asyncio.run(main())


def test_always_fresh_builds_on_every_read(monkeypatch):
    monkeypatch.setattr(shared_view, "ALWAYS_FRESH", True)
    build, calls = counting()
    v = View(build, max_age=60)
    assert v.get() == 1 and v.get() == 2

    async def main():
        return await v.aget()
    assert asyncio.run(main()) == 3


def test_async_reads_never_build_on_the_event_loop():
    loop_thread = []

    def build():
        loop_thread.append(threading.current_thread() is threading.main_thread())
        return 1
    v = View(build, max_age=60)

    async def main():
        await v.aget()
        v.invalidate()
        await v.aget()
    asyncio.run(main())
    assert loop_thread == [False, False]


# --- recent(): the same for an async function's answer (whole endpoint answers: app list, door, an app's status)

def test_recent_a_flood_of_calls_runs_the_function_once():
    from backend.shared_view import recent
    runs = []

    @recent(60)
    async def answer(x):
        runs.append(x)
        await asyncio.sleep(0.05)
        return {"x": x, "n": len(runs)}

    async def main():
        a = await asyncio.gather(*(answer(1) for _ in range(300)))
        b = await asyncio.gather(*(answer(2) for _ in range(300)))
        return a, b
    a, b = asyncio.run(main())
    assert all(r == {"x": 1, "n": 1} for r in a) and all(r == {"x": 2, "n": 2} for r in b) and runs == [1, 2]


def test_recent_serves_the_old_answer_while_one_refresh_runs():
    from backend.shared_view import recent
    runs = []

    @recent(0.01)
    async def answer():
        runs.append(1)
        await asyncio.sleep(0.1)
        return len(runs)

    async def main():
        first = await answer()
        await asyncio.sleep(0.02)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        quick = await asyncio.gather(*(answer() for _ in range(50)))
        waited = loop.time() - t0
        await asyncio.sleep(0.15)
        return first, quick, waited, len(runs)
    first, quick, waited, n = asyncio.run(main())
    assert first == 1 and set(quick) == {1} and waited < 0.05 and n == 2


def test_recent_invalidate_makes_the_next_call_wait_for_a_new_answer():
    from backend.shared_view import recent
    runs = []

    @recent(60)
    async def answer():
        runs.append(1)
        return len(runs)

    async def main():
        a = await answer()
        answer.invalidate()
        return a, await answer(), await answer()
    assert asyncio.run(main()) == (1, 2, 2)


def test_recent_an_error_without_an_answer_reaches_the_caller_and_an_old_answer_survives_one():
    from backend.shared_view import recent
    state = {"fail": True}

    @recent(60)
    async def answer():
        if state["fail"]:
            raise ValueError("down")
        return "ok"

    async def main():
        with pytest.raises(ValueError):
            await answer()
        state["fail"] = False
        ok = await answer()
        state["fail"] = True
        answer.invalidate()
        return ok, await answer()
    assert asyncio.run(main()) == ("ok", "ok")


def test_recent_always_fresh_calls_through(monkeypatch):
    from backend.shared_view import recent
    monkeypatch.setattr(shared_view, "ALWAYS_FRESH", True)
    runs = []

    @recent(60)
    async def answer():
        runs.append(1)
        return len(runs)

    async def main():
        return await answer(), await answer()
    assert asyncio.run(main()) == (1, 2)
