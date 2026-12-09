"""A plugin cloned but not set up is not "installed" (2026-12-06: after "Not now" the Plugins card listed it as
installed although its setup.sh never ran). Cloning marks the folder; a setup.sh that runs through clears the mark."""
from pathlib import Path

from backend.plugins import sources as S
from installer import plugins as P

SRC = S.PluginSource(id="my-plugin", name="My plugin", repo="https://example.org/me/my-plugin",
                     manifest_id="my-plugin", capabilities=("tts",))


def test_marks(tmp_path: Path):
    d = tmp_path / "p"
    d.mkdir()
    assert P.is_set_up(d)                                  # folders from before (or set up by hand) count as set up
    P.mark_not_set_up(d)
    assert not P.is_set_up(d)
    P.mark_set_up(d)
    assert P.is_set_up(d)
    P.mark_set_up(d)                                       # twice is fine


def test_listed_as_not_set_up_until_setup_ran():
    assert S.state(SRC, {"my-plugin"}, "linux", not_set_up={"my-plugin"}) == "not_set_up"
    assert S.state(SRC, {"my-plugin"}, "linux") == "installed"
    rows = S.listing([SRC], {"my-plugin"}, "linux", not_set_up={"my-plugin"})
    assert rows[0]["state"] == "not_set_up"


def test_add_marks_a_clone_with_a_setup_script(tmp_path: Path, monkeypatch):
    def clone(url, dest):
        dest.mkdir(parents=True)
        (dest / "setup.sh").write_text("#!/bin/sh\n")
    monkeypatch.setattr(P, "describe", lambda d: {"id": "x", "name": "X", "dir": str(d), "setup": (d / "setup.sh").is_file()})
    P.add("https://example.org/me/x", tmp_path, clone=clone)
    assert not P.is_set_up(tmp_path / "x")


def test_add_without_a_setup_script_waits_for_the_owners_yes_too(tmp_path: Path, monkeypatch):
    """Until 2026-12-09 such a clone counted as set up at once; the security review found its start command then ran
    without the owner's yes. Now the yes (install job confirm, or the CLI's question) clears the mark."""
    monkeypatch.setattr(P, "describe", lambda d: {"id": "y", "name": "Y", "dir": str(d), "setup": False})
    P.add("https://example.org/me/y", tmp_path, clone=lambda url, dest: dest.mkdir(parents=True))
    assert not P.is_set_up(tmp_path / "y")


def test_a_setup_that_runs_through_clears_the_mark(tmp_path: Path, monkeypatch):
    import asyncio
    from backend.plugins import install_jobs as J
    (tmp_path / "p").mkdir()
    P.mark_not_set_up(tmp_path / "p")
    monkeypatch.setattr(J, "_plugins_dir", lambda: tmp_path)

    class Done:
        def wait(self):
            return 0
    job = {"id": "j1", "folder": "p", "state": "setting_up", "plan": {"folder": "p"}}
    asyncio.run(J._wait(job, Done()))
    assert job["state"] == "done" and P.is_set_up(tmp_path / "p")


def test_a_plugin_not_set_up_is_never_started(tmp_path: Path, monkeypatch):
    """Starting it would only fail (no environment yet) -- the gateway says why instead."""
    import asyncio
    from types import SimpleNamespace
    from backend.plugins import registry
    from backend.routers import plugins as R
    (tmp_path / "p").mkdir()
    P.mark_not_set_up(tmp_path / "p")
    m = SimpleNamespace(id="p", name="P", port=9999, external=False, project_dir=tmp_path / "p")
    plugin = registry.Plugin("p", "P", 9999, {}, m)

    async def down(p):
        return False
    monkeypatch.setattr(registry, "running", down)
    monkeypatch.setattr(registry.asyncio, "to_thread", lambda *a, **k: (_ for _ in ()).throw(AssertionError("started")))
    assert asyncio.run(registry.ensure_running(plugin)) is False
    assert "not set up" in R.start_problem(plugin)
