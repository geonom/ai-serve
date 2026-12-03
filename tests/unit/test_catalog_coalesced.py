"""Plugin catalogs asked many times at once build once (2026-12-03): the Playground asks for the image catalog seven
times on load (generate, edit, style, upscale, ...). Each missed the 10 s cache and rebuilt it -- seven times every
image plugin's status and catalog, and image-serve's status asks the gateway back: seven parallel requests took
52 s instead of 0.6. Now concurrent callers share one build (backend/plugins/coalesce.py)."""
import asyncio

import pytest

from backend.plugins import advice, audio_gen, images, llm, video_gen, vision
from backend.plugins.coalesce import coalesced


def test_concurrent_calls_share_one_run():
    runs = []

    @coalesced
    async def build(x, fresh=False):
        runs.append(x)
        await asyncio.sleep(0.05)
        return x * 2

    async def scenario():
        out = await asyncio.gather(*(build(1) for _ in range(7)), build(2), build(1, fresh=True))
        assert out == [2] * 7 + [4, 2]
        assert sorted(runs) == [1, 1, 2]          # one per distinct call, not seven
        await build(1)                            # the first run is over: a later call runs again
        assert runs.count(1) == 3
    asyncio.run(scenario())


def test_an_error_reaches_every_waiter_and_is_not_kept():
    runs = []

    @coalesced
    async def broken():
        runs.append(1)
        await asyncio.sleep(0.01)
        raise ValueError("no")

    async def scenario():
        res = await asyncio.gather(*(broken() for _ in range(3)), return_exceptions=True)
        assert all(isinstance(r, ValueError) for r in res) and len(runs) == 1
        with pytest.raises(ValueError):
            await broken()
        assert len(runs) == 2
    asyncio.run(scenario())


def test_a_waiter_that_goes_away_doesnt_cancel_the_others():
    @coalesced
    async def slow():
        await asyncio.sleep(0.1)
        return "ok"

    async def scenario():
        a = asyncio.ensure_future(slow())
        b = asyncio.ensure_future(slow())
        await asyncio.sleep(0.01)
        a.cancel()
        assert await b == "ok"
    asyncio.run(scenario())


def test_seven_image_catalogs_at_once_ask_each_plugin_once(monkeypatch):
    asked = []

    class P:
        def __init__(self, i):
            self.id = i

    async def ask(p):
        asked.append(p.id)
        await asyncio.sleep(0.05)
        return [{"id": f"{p.id}-model", "plugin": p.id}], []
    monkeypatch.setattr(images.registry, "providers", lambda cap: [P("comfyui"), P("sd-serve")])
    monkeypatch.setattr(images, "_ask", ask)
    images.invalidate()

    async def scenario():
        results = await asyncio.gather(*(images.catalog() for _ in range(7)))
        assert all(len(r[0]) == 2 for r in results)
    asyncio.run(scenario())
    assert sorted(asked) == ["comfyui", "sd-serve"]
    images.invalidate()


@pytest.mark.parametrize("module", [images, video_gen, audio_gen, vision, llm, advice])
def test_every_plugin_catalog_is_coalesced(module):
    assert getattr(module.catalog, "__coalesced__", False), module.__name__
