"""backend/plugins/sources.py -- the plugins ai-serve knows how to install (owner, 2026-12-03). Pure rules.

The list is what a click may install (dashboard, `./ai-serve setup`, the Playground's suggestions); plugins can
still come any time by a git URL the owner gives -- discovery stays open. So the list must be safe to act on:
- only git URLs `plugin add` accepts (https / ssh, no options, no local paths); ids plain folder names;
- official entries ship with ai-serve; the owner adds own ones in plugin_sources.json -- an own entry can never
  replace an official one (same id or same repo), a broken entry is an error for that entry only;
- an entry names the manifest id its app will have, so "installed" is read from what is really discovered;
- an official plugin whose repository isn't published yet is listed, but can't be installed."""
import pytest

from backend.plugins import sources as S

OFFICIAL_IDS = {"ai-serve-tts", "ai-serve-stt", "ai-serve-image", "ai-serve-sd", "ai-serve-vision", "ai-serve-piper",
                "ai-serve-strata", "ai-serve-benchmark", "ai-serve-web", "ai-serve-code", "ai-serve-mail",
                "ai-serve-searxng", "ai-serve-mote", "ai-serve-assistant", "ai-serve-folders", "ai-serve-maps", "ai-serve-nextcloud",
                "ai-serve-libreoffice", "ai-serve-brain", "ai-serve-ocr", "ai-serve-splash"}


def test_the_official_list():
    srcs, errors = S.load(None)
    assert not errors
    by = {s.id: s for s in srcs}
    assert set(by) == OFFICIAL_IDS
    assert all(s.official and s.repo.startswith("https://github.com/geonom/ai-serve-") for s in srcs)
    assert by["ai-serve-image"].manifest_id == "comfyui" and set(by["ai-serve-image"].capabilities) >= {"image", "video", "audio"}
    # every official plugin has its repository (2026-12-03; search, searxng, code, mail since 2026-12-11; brain, ocr
    # 2026-12-12; splash 2026-12-13)
    assert all(s.published for s in srcs)
    assert by["ai-serve-vision"].capabilities == ("vision",)


def own(**kw):
    return {"id": "my-plugin", "name": "My plugin", "repo": "https://example.org/me/my-plugin",
            "capabilities": ["translate"], **kw}


def test_own_entries_are_added():
    srcs, errors = S.load({"plugins": [own(description="DeepL-like", size_gb=1.5)]})
    mine = [s for s in srcs if s.id == "my-plugin"][0]
    assert not errors and not mine.official and mine.published and mine.manifest_id == "my-plugin"
    assert mine.capabilities == ("translate",) and mine.size_gb == 1.5


@pytest.mark.parametrize("bad,why", [
    (own(repo="file:///etc"), "repo"),
    (own(repo="/home/x/repo"), "repo"),
    (own(repo="--upload-pack=evil"), "repo"),
    (own(repo="https://example.org/a b"), "repo"),
    (own(id="../x"), "id"),
    (own(id="Has Space"), "id"),
    (own(capabilities=["teleport"]), "capabilit"),
    (own(capabilities=[]), "capabilit"),
    (own(name=""), "name"),
    (own(size_gb=-1), "size"),
    (own(extra_field=1), "unknown"),
    (own(manifest_id="NO"), "manifest"),
    (own(setup_args=["a b"]), "setup_args"),
    (own(setup_args="--x"), "setup_args"),
])
def test_bad_own_entries_are_errors_for_that_entry_only(bad, why):
    srcs, errors = S.load({"plugins": [bad, own(id="fine", repo="https://example.org/me/fine")]})
    assert any(why in e for e in errors), errors
    assert "fine" in {s.id for s in srcs} and len([s for s in srcs if not s.official]) == 1


def test_an_own_entry_never_replaces_an_official_one():
    srcs, errors = S.load({"plugins": [own(id="ai-serve-tts"), own(id="x", repo="https://github.com/geonom/ai-serve-tts")]})
    tts = [s for s in srcs if s.id == "ai-serve-tts"]
    assert len(tts) == 1 and tts[0].official and len(errors) == 2


def test_the_file_must_have_the_right_shape():
    for data in ([], {"plugins": "x"}, {"other": []}):
        srcs, errors = S.load(data)
        assert errors and {s.id for s in srcs} == OFFICIAL_IDS


class TestListing:
    def test_states(self):
        srcs, _ = S.load({"plugins": [own(platforms=["linux"])]})
        rows = {r["id"]: r for r in S.listing(srcs, installed={"comfyui", "tts-serve"}, platform="darwin")}
        assert rows["ai-serve-image"]["state"] == "installed"        # by its manifest id comfyui
        assert rows["ai-serve-tts"]["state"] == "installed"
        assert rows["ai-serve-piper"]["state"] == "missing"
        assert rows["my-plugin"]["state"] == "unsupported"            # linux only, this is a Mac
        unpublished = [s.id for s in srcs if not s.published]
        for i in unpublished:
            if rows[i]["state"] != "installed":       # a Linux-only one is "unsupported" on this Mac first
                assert rows[i]["state"] in ("unpublished", "unsupported")

    def test_rows_carry_what_a_page_shows(self):
        srcs, _ = S.load(None)
        row = S.listing(srcs, installed=set(), platform="linux")[0]
        assert {"id", "name", "repo", "capabilities", "description", "size_gb", "license", "official", "state",
                "manifest_id"} <= set(row)

    def test_for_a_capability(self):
        srcs, _ = S.load(None)
        assert {s.id for s in S.providing(srcs, "tts")} == {"ai-serve-tts", "ai-serve-piper"}


def test_endpoint(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from backend import config
    from backend.main import app
    from backend.plugins import registry
    f = tmp_path / "plugin_sources.json"
    f.write_text(json.dumps({"plugins": [own(), own(id="bad id")]}))
    monkeypatch.setattr(config, "PLUGIN_SOURCES_FILE", str(f))
    monkeypatch.setattr(registry, "_manifests", lambda: [SimpleNamespace(id="piper", provides={"tts": object()}),
                                                         SimpleNamespace(id="someones-own", provides={"translate": 1})])
    d = TestClient(app, client=("127.0.0.1", 50000)).get("/api/plugins/available").json()
    rows = {r["id"]: r for r in d["plugins"]}
    assert rows["ai-serve-piper"]["state"] == "installed" and rows["my-plugin"]["state"] == "missing"
    assert len(d["errors"]) == 1 and "bad id" in d["errors"][0]
    assert d["capabilities_present"] == ["translate", "tts"]       # also a plugin that isn't in the list

    # cloned, setup.sh not run through yet: not installed
    from installer.plugins import mark_not_set_up
    (tmp_path / "piper").mkdir()
    mark_not_set_up(tmp_path / "piper")
    monkeypatch.setattr(registry, "_manifests", lambda: [SimpleNamespace(id="piper", provides={"tts": 1},
                                                                         project_dir=tmp_path / "piper")])
    d = TestClient(app, client=("127.0.0.1", 50000)).get("/api/plugins/available").json()
    assert {r["id"]: r for r in d["plugins"]}["ai-serve-piper"]["state"] == "not_set_up"



def test_setup_args():
    srcs, errors = S.load({"plugins": [own(setup_args=["--models", "a,b"])]})
    assert not errors and S.find(srcs, "my-plugin").setup_args == ("--models", "a,b")
    # owner 2026-12-08: installing it for videos downloaded an image model (9.3 GB) unasked -- the click install sets
    # up ComfyUI only; the models are chosen afterwards (the plugin's download list, preselected by its suggestions)
    assert S.find(srcs, "ai-serve-image").setup_args == ()



def test_an_unpublished_entry_is_listed_not_installable():
    from dataclasses import replace
    s = replace(S.find(S.load(None)[0], "ai-serve-sd"), published=False)
    assert S.state(s, set(), "linux") == "unpublished" and S.state(s, {"sd-serve"}, "linux") == "installed"


def test_the_benchmark_is_an_official_plugin_that_provides_no_capability():
    # owner 2026-12-08: the benchmark is installable by a click like the other plugins; it is an app (results pages),
    # not a capability of the gateway, so nothing asks for it and nothing counts it as providing anything
    srcs, _ = S.load(None)
    b = S.find(srcs, "ai-serve-benchmark")
    assert b and b.official and b.published and b.capabilities == () and b.manifest_id == "benchmark"
    assert b.repo == "https://github.com/geonom/ai-serve-benchmark" and b.license == "AGPL-3.0"
    assert all(b not in S.providing(srcs, c) for c in ("tts", "stt", "image", "llm", "vision"))
    assert S.state(b, [], "linux") == "missing" and S.state(b, ["benchmark"], "linux") == "installed"


def test_each_plugin_says_what_it_does_on_this_kind_of_machine_and_about_model_licences():
    # owner's Mac test 2026-12-08: descriptions listed model names in English; nothing said what runs on this Mac
    # (video was documented for 16/24 GB cards only), and LTX's licence limit wasn't visible before installing
    srcs, _ = S.load(None)
    image = S.find(srcs, "ai-serve-image")
    rows = {r["id"]: r for r in S.listing(srcs, [], "darwin", machine="apple")}
    assert "4 min" in rows["ai-serve-image"]["here"] and "video" in rows["ai-serve-image"]["here"].lower()
    assert "10 million" in rows["ai-serve-image"]["model_licenses"]
    nv = {r["id"]: r for r in S.listing(srcs, [], "linux", machine="nvidia")}
    assert nv["ai-serve-image"]["here"] != rows["ai-serve-image"]["here"]
    assert {r["id"]: r for r in S.listing(srcs, [], "linux", machine="cpu")}["ai-serve-image"]["here"]
    for s in srcs:                                                     # every official one says it in plain words
        if s.official:
            assert s.description and not any(w in s.description for w in ("Qwen-Image(-Edit)", "OmniVoice"))
            assert all(s.here.get(k) for k in ("apple", "nvidia", "cpu")), s.id
    assert S.machine_kind("darwin", "arm64", nvidia=False) == "apple"
    assert S.machine_kind("linux", "x86_64", nvidia=True) == "nvidia" and S.machine_kind("linux", "x86_64", False) == "cpu"


def test_every_official_plugin_text_has_its_german():
    # the dashboard translates them with tx() (frontend/i18n.de.js); owner's Mac test: they stood in English
    import json, re
    from pathlib import Path
    de = (Path(__file__).resolve().parents[2] / "frontend/i18n.de.js").read_text(encoding="utf-8")
    keys = {json.loads(m) for m in re.findall(r'^\s*("(?:[^"\\\\]|\\\\.)*")\s*:', de, re.M)}
    srcs, _ = S.load(None)
    for s in srcs:
        if s.official:
            for t in [s.name, s.description, s.model_licenses, *s.here.values()]:
                assert not t or t in keys or t in ("Strata", "Benchmark"), t


def test_the_second_brain_is_listed():
    # owner 2026-12-11: notes for the assistant and other agents, in a Nextcloud folder; no GPU
    srcs, _ = S.load(None)
    b = S.find(srcs, "ai-serve-brain")
    assert b.capabilities == ("tools",) and b.manifest_id == "brain" and not b.platforms


def test_splash_is_for_macs():
    # owner 2026-12-13: language models on a Mac (M3+, macOS 26.4+) through Splash
    srcs, _ = S.load(None)
    m = S.find(srcs, "ai-serve-splash")
    assert m.platforms == ("darwin",) and m.capabilities == ("llm",) and m.manifest_id == "splash"
    assert S.state(m, set(), "darwin") == "missing" and S.state(m, set(), "linux") == "unsupported"


def test_mote_is_for_macs():
    # owner 2026-12-11: Qwen4-35B-A3B through mote (Zig + Metal) for the Mac crowd, also in the dashboard's list
    srcs, _ = S.load(None)
    m = S.find(srcs, "ai-serve-mote")
    assert m.platforms == ("darwin",) and m.capabilities == ("llm",) and m.manifest_id == "mote"
    assert "Apache-2.0" in m.model_licenses
    assert S.state(m, [], "linux") == "unsupported"


def test_the_assistant_is_listed():
    # owner 2026-12-11: installable with a click like the tool plugins it uses
    srcs, _ = S.load(None)
    a = S.find(srcs, "ai-serve-assistant")
    assert a.capabilities == ("assistant",) and a.manifest_id == "assistant" and a.published


def test_the_code_sandbox_runs_on_a_mac_too():
    # owner 2026-12-13: sandbox-exec on macOS (ai-serve-code), its escape tests green on GitHub's macOS runner
    srcs, _ = S.load(None)
    m = S.find(srcs, "ai-serve-code")
    assert set(m.platforms) == {"linux", "darwin"}
    assert S.state(m, set(), "darwin") == "missing" and S.state(m, set(), "linux") == "missing"
