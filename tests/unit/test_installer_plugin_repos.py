"""The installer takes each plugin from its own repository (step A3, owner 2026-12-03): every plugin offer names its
git URL and is cloned into plugins/ai-serve-<kind>; a folder from the time the plugins came bundled is used instead
(adopted first when a pull took its code), never a second copy next to it. vision-serve is offered too."""
from pathlib import Path

import pytest

from installer import offers as O
from installer import steps as S

MACHINE = O.Machine(system="Linux", machine="x86_64", nvidia=True, gpus_mb=(24576,), ram_mb=65536, disk_free_gb=500)


def by_id():
    return {o.id: o for o in O.offers(MACHINE)}


def test_every_plugin_offer_comes_from_its_own_repository():
    for o in O.offers(MACHINE):
        if o.plugin:
            assert o.git == f"https://github.com/geonom/{o.plugin}" and o.plugin.startswith("ai-serve-"), o.id


def test_vision_is_offered_not_suggested():
    v = by_id()["vision-faces"]
    assert v.plugin == "ai-serve-vision" and v.setup == ("setup.sh",)
    rec = {oid: yes for oid, yes, _ in O.recommend(MACHINE)}
    assert rec["vision-faces"] is False


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "HERE", tmp_path)
    calls = []
    monkeypatch.setattr(S.P, "add", lambda url, d, name: calls.append(("clone", url, name)) or (d / name).mkdir(parents=True))
    monkeypatch.setattr(S.P, "adopt", lambda url, folder, d: calls.append(("adopt", url, folder.name)))
    monkeypatch.setattr(S, "run", lambda cmd, cwd, report, env=None, **kw: calls.append(("run", Path(cwd).name, cmd[1:])))
    return tmp_path / "plugins", calls


class R:
    def log(self, *a):
        pass


def test_fresh_machine_clones(plugins):
    root, calls = plugins
    S.setup_plugin(by_id()["stt-whisper"], R())
    assert calls[0] == ("clone", "https://github.com/geonom/ai-serve-stt", "ai-serve-stt")
    assert calls[1][:2] == ("run", "ai-serve-stt")


def test_a_bundled_folder_is_used_as_it_is(plugins):
    root, calls = plugins
    (root / "stt-serve").mkdir(parents=True)
    (root / "stt-serve" / "llama-serve.service.json").write_text("{}")
    S.setup_plugin(by_id()["stt-whisper"], R())
    assert calls == [("run", "stt-serve", calls[0][2])]


def test_a_bundled_folder_without_its_code_is_adopted(plugins):
    root, calls = plugins
    (root / "image-serve" / "ComfyUI").mkdir(parents=True)
    S.setup_plugin(by_id()["image-comfyui"], R())
    assert calls[0] == ("adopt", "https://github.com/geonom/ai-serve-image", "image-serve")
    assert calls[1][:2] == ("run", "image-serve")


def test_a_setup_that_ran_through_takes_the_not_set_up_mark_away(plugins, monkeypatch):
    # owner's Mac test 2026-12-08: Piper, Iris and Whisper ran, but the dashboard called them "downloaded, not set up
    # yet" -- the terminal and the dashboard took the mark away after setup.sh, the setup page didn't
    root, calls = plugins
    monkeypatch.setattr(S.P, "add", lambda url, d, name: (d / name).mkdir(parents=True) or S.P.mark_not_set_up(d / name))
    S.setup_plugin(by_id()["stt-whisper"], R())
    assert S.P.is_set_up(root / "ai-serve-stt")


def test_a_setup_that_failed_keeps_the_mark(plugins, monkeypatch):
    import subprocess
    root, _ = plugins
    monkeypatch.setattr(S.P, "add", lambda url, d, name: (d / name).mkdir(parents=True) or S.P.mark_not_set_up(d / name))

    def broken(cmd, cwd, report, env=None, **kw):
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(S, "run", broken)
    with pytest.raises(subprocess.CalledProcessError):
        S.setup_plugin(by_id()["stt-whisper"], R())
    assert not S.P.is_set_up(root / "ai-serve-stt")
