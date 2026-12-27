"""A read view that any number of callers share (tests tests/unit/test_shared_view.py).

The rule (owner 2026-12-24: "Sowas darf ja nie dazu führen, dass der Gateway so leicht überlastet werden kann"): how
often a view is rebuilt depends on time, never on how often it is asked. That evening one stuck dashboard tab polled
an apps view five times a second; every call rebuilt the app list on the event loop and asked a plugin four times,
and the gateway ran 97 % busy for everyone.

- A view is built by a plain function, always in a worker thread -- never on the event loop.
- Readers get the last value at once. When it is older than `max_age`, one refresh starts in the background and the
  readers keep getting the old value meanwhile (stale while revalidating) -- so at most one build per `max_age`,
  however many readers.
- Only the very first read (no value yet) waits for a build; concurrent first readers share it.
- `invalidate()` after an action (start, stop, share): the next `aget()` waits for a build that began after it, so
  the page shows the change; `get()` (sync callers) never waits, it starts that build and returns the old value.
- A failing refresh keeps the old value and is retried no sooner than `max_age` later; without any value the error
  reaches the reader.

`ALWAYS_FRESH` (tests): every read builds anew, as before views existed -- tests swap the inputs mid-test."""
import asyncio
import concurrent.futures
import logging
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("ai-serve-ui.shared_view")

ALWAYS_FRESH = False
_NONE = object()


class View:
    def __init__(self, build: Callable[[], Any], max_age: float, name: str = "") -> None:
        self.build, self.max_age, self.name = build, max_age, name or getattr(build, "__name__", "view")
        self._lock = threading.Lock()
        self._value: Any = _NONE
        self._at = 0.0            # when the value was built (started)
        self._tried = 0.0         # when the last build started
        self._built = 0           # the generation the value was built for
        self._wanted = 0          # raised by invalidate()
        self._flight: Optional[concurrent.futures.Future] = None

    # --- the build, in its own thread
    def _start(self) -> concurrent.futures.Future:
        """The running build, or a new one (call with the lock held)."""
        if self._flight is not None and not self._flight.done():
            return self._flight
        fut: concurrent.futures.Future = concurrent.futures.Future()
        gen, started = self._wanted, time.monotonic()
        self._flight, self._tried = fut, started

        def run() -> None:
            try:
                value = self.build()
            except BaseException as e:   # noqa: BLE001 -- handed to the waiting readers
                if self._value is not _NONE:
                    logger.warning(f"{self.name}: refresh failed, keeping the last value: {e}")
                fut.set_exception(e)
                return
            with self._lock:
                self._value, self._at, self._built = value, started, max(self._built, gen)
            fut.set_result(value)
        threading.Thread(target=run, name=f"view-{self.name}", daemon=True).start()
        return fut

    def _current(self) -> bool:
        return self._value is not _NONE and self._built >= self._wanted

    def _refresh_if_old(self) -> None:
        now = time.monotonic()
        if now - self._at > self.max_age and now - self._tried > self.max_age:
            self._start()

    # --- readers
    def get(self) -> Any:
        """For sync code: the value at once (waits only when there is none yet)."""
        if ALWAYS_FRESH:
            return self.build()
        with self._lock:
            if self._value is not _NONE:
                if not self._current() and (self._flight is None or self._flight.done()):
                    self._start()
                else:
                    self._refresh_if_old()
                return self._value
            fut = self._start()
        return fut.result()

    async def aget(self) -> Any:
        """For async code: never builds on the loop; after invalidate() waits for the new value."""
        if ALWAYS_FRESH:
            return await asyncio.to_thread(self.build)
        while True:
            with self._lock:
                if self._current():
                    self._refresh_if_old()
                    return self._value
                fut = self._start()
            try:
                await asyncio.wrap_future(fut)
            except Exception:
                with self._lock:
                    if self._value is not _NONE:
                        return self._value     # an old value beats an error page
                raise
            with self._lock:
                if self._value is not _NONE and self._built < self._wanted and self._flight is fut:
                    # the build that just ended began before the invalidation: one more round
                    continue

    def invalidate(self) -> None:
        with self._lock:
            self._wanted += 1

    def clear(self) -> None:
        """Forget the value (tests)."""
        with self._lock:
            self._value, self._at, self._tried, self._built, self._wanted = _NONE, 0.0, 0.0, 0, 0


class _Entry:
    __slots__ = ("value", "at", "tried", "built", "wanted", "task")

    def __init__(self) -> None:
        self.value: Any = _NONE
        self.at = self.tried = 0.0
        self.built = self.wanted = 0
        self.task: Optional["asyncio.Task"] = None


def recent(max_age: float, name: str = "") -> Callable:
    """The same rule for an async function's answer (one per argument set): callers share one run, get the last answer
    at once and refresh it at most once per `max_age`. The wrapper has `invalidate()` (all argument sets) and
    `clear()`. Meant for whole endpoint answers that do I/O (health checks, asking a plugin)."""
    def deco(fn: Callable) -> Callable:
        import functools
        entries: dict = {}
        label = name or fn.__name__

        def start(e: _Entry, loop: "asyncio.AbstractEventLoop", args: tuple, kw: dict) -> "asyncio.Task":
            if e.task is not None and not e.task.done():
                return e.task
            gen, started = e.wanted, time.monotonic()
            e.tried = started

            async def run() -> Any:
                value = await fn(*args, **kw)
                e.value, e.at, e.built = value, started, max(e.built, gen)
                return value
            e.task = loop.create_task(run())

            def quiet(t: "asyncio.Task") -> None:     # a background refresh nobody awaited: log, don't warn
                if not t.cancelled() and t.exception() is not None and e.value is not _NONE:
                    logger.warning(f"{label}: refresh failed, keeping the last answer: {t.exception()}")
            e.task.add_done_callback(quiet)
            return e.task

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kw: Any) -> Any:
            if ALWAYS_FRESH:
                return await fn(*args, **kw)
            loop = asyncio.get_running_loop()
            key = (id(loop), args, tuple(sorted(kw.items())))
            e = entries.get(key)
            if e is None:
                if len(entries) > 512:
                    entries.clear()
                e = entries[key] = _Entry()
            while True:
                if e.value is not _NONE and e.built >= e.wanted:
                    now = time.monotonic()
                    if now - e.at > max_age and now - e.tried > max_age:
                        start(e, loop, args, kw)
                    return e.value
                task = start(e, loop, args, kw)
                try:
                    await asyncio.shield(task)
                except Exception:
                    if e.value is not _NONE:
                        return e.value
                    raise
                if e.built >= e.wanted:
                    return e.value

        def invalidate() -> None:
            for e in list(entries.values()):
                e.wanted += 1

        wrapper.invalidate = invalidate
        wrapper.clear = entries.clear
        return wrapper
    return deco
