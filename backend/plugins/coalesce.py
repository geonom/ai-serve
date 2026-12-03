"""Concurrent calls of one async function share one run -- for the plugin catalogs (tests
tests/unit/test_catalog_coalesced.py). 2026-12-03: the Playground asks for the image catalog seven times on load; each
call missed the cache and rebuilt it, every rebuild asked every image plugin for its status and catalog, and
image-serve's status asks the gateway back -- seven parallel requests took 52 s instead of 0.6.

Calls with the same arguments while one runs await that run (its result, or its error); afterwards the next call
runs anew. A caller that goes away doesn't cancel the run for the others."""
import asyncio
import functools
from typing import Any, Awaitable, Callable, Dict, Tuple


def coalesced(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    flights: Dict[Tuple, "asyncio.Task"] = {}

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kw: Any) -> Any:
        loop = asyncio.get_running_loop()
        key = (id(loop), args, tuple(sorted(kw.items())))
        task = flights.get(key)
        if task is None or task.done():
            task = loop.create_task(fn(*args, **kw))
            flights[key] = task

            def forget(t: "asyncio.Task", key: Tuple = key) -> None:
                if flights.get(key) is t:
                    del flights[key]
            task.add_done_callback(forget)
        return await asyncio.shield(task)

    wrapper.__coalesced__ = True
    return wrapper
