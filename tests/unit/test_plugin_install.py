"""Installing a plugin by a click (backend/plugins/install.py, pure) -- step B2 (owner 2026-12-03, TODO.md).

Threat model: installing runs someone else's code (the plugin's setup.sh) as the owner. So:
- only the owner, at home: requests from this machine or the owner's own devices -- never with only the API key,
  never through the door (a request that carries a door identity, e.g. forwarded by the Playground);
- the body is exactly {"id"} (an entry of the list of known plugins, sources.py) or {"url"} (+ optional "name"),
  checked like `./ai-serve plugin add`; an installed, unpublished or unsupported entry is refused;
- the plan shown before the yes is built from data only (the list entry, the manifest, the command) -- nothing of
  the cloned repository runs before the owner says yes;
- a job only moves forward along its steps; nothing is deleted automatically."""
import pytest

from backend.plugins import install as I
from backend.plugins import sources as S

SRCS, _ = S.load({"plugins": [{"id": "my-plugin", "name": "Mine", "repo": "https://example.org/me/my-plugin",
                               "capabilities": ["translate"], "setup_args": ["--fast"]}]})


class TestWho:
    @pytest.mark.parametrize("reason", ["this machine", "owner's tailnet device", "owner via Tailscale Serve"])
    def test_the_owner_at_home(self, reason):
        assert I.refusal(reason, {}) is None

    @pytest.mark.parametrize("reason", ["API key", "public API (own key)", "", None])
    def test_others_never(self, reason):
        assert I.refusal(reason, {})

    @pytest.mark.parametrize("header", ["X-AI-Serve-Person", "x-llama-serve-identity", "X-Pomerium-Jwt-Assertion"])
    def test_never_through_the_door(self, header):
        assert "door" in I.refusal("this machine", {header: "someone"})


class TestTarget:
    def t(self, body, installed=(), platform="linux"):
        return I.target(body, SRCS, set(installed), platform)

    def test_by_id(self):
        tg = self.t({"id": "my-plugin"})
        assert tg.folder == "my-plugin" and tg.url == "https://example.org/me/my-plugin" and tg.setup_args == ("--fast",)

    def test_by_url_of_an_official_plugin_takes_its_entry(self):
        tg = self.t({"url": "https://github.com/geonom/ai-serve-piper"})
        assert tg.source.id == "ai-serve-piper" and tg.setup_args[0] == "--voices"

    def test_by_any_url(self):
        tg = self.t({"url": "https://example.org/someone/their-plugin.git", "name": "theirs"})
        assert tg.folder == "theirs" and tg.source is None and tg.setup_args == ()

    @pytest.mark.parametrize("body,status", [
        ({}, 400), ({"id": "x", "url": "https://a.org/b/c"}, 400), ({"id": "my-plugin", "more": 1}, 400),
        ({"id": "nope"}, 400), ({"url": "file:///etc"}, 400), ({"url": "https://a.org/b/c", "name": "../x"}, 400),
        ({"id": 5}, 400), ([], 400),
    ])
    def test_refused(self, body, status):
        with pytest.raises(I.InstallError) as e:
            self.t(body)
        assert e.value.status == status

    def test_installed_is_409(self):
        with pytest.raises(I.InstallError) as e:
            self.t({"id": "ai-serve-piper"}, installed={"piper"})
        assert e.value.status == 409

    def test_unpublished_is_400(self, monkeypatch):
        from dataclasses import replace
        srcs = [replace(s, published=False) if s.id == "ai-serve-tts" else s for s in SRCS]
        with pytest.raises(I.InstallError) as e:
            I.target({"id": "ai-serve-tts"}, srcs, set(), "linux")
        assert e.value.status == 400 and "published" in e.value.detail

    def test_unsupported_platform(self):
        with pytest.raises(I.InstallError) as e:
            self.t({"id": "ai-serve-strata"}, platform="darwin")
        assert e.value.status == 400 and "darwin" in e.value.detail


class TestPlan:
    def test_from_data_only(self):
        tg = I.target({"id": "my-plugin"}, SRCS, set(), "linux")
        info = {"id": "mine", "name": "Mine", "dir": "/p/my-plugin", "port": 8123, "provides": ["translate"],
                "setup": True}
        plan = I.plan(tg, info)
        assert plan["setup"]["command"] == ["bash", "setup.sh", "--fast"] and plan["setup"]["cwd"] == "/p/my-plugin"
        assert "https://example.org/me/my-plugin" in plan["warning"] and plan["provides"] == ["translate"]
        assert plan["manifest_id"] == "mine"

    def test_no_setup_script(self):
        tg = I.target({"id": "my-plugin"}, SRCS, set(), "linux")
        plan = I.plan(tg, {"id": "mine", "name": "Mine", "dir": "/p/x", "port": 1, "provides": [], "setup": False})
        assert plan["setup"] is None


class TestSteps:
    @pytest.mark.parametrize("a,b", [("cloning", "awaiting_confirmation"), ("cloning", "failed"),
                                     ("cloning", "done"), ("awaiting_confirmation", "setting_up"),
                                     ("awaiting_confirmation", "declined"), ("setting_up", "done"),
                                     ("setting_up", "failed"), ("setting_up", "cancelled")])
    def test_allowed(self, a, b):
        assert I.advance(a, b) == b

    @pytest.mark.parametrize("a,b", [("cloning", "setting_up"), ("declined", "setting_up"), ("done", "setting_up"),
                                     ("failed", "awaiting_confirmation"), ("awaiting_confirmation", "done")])
    def test_refused(self, a, b):
        with pytest.raises(I.InstallError) as e:
            I.advance(a, b)
        assert e.value.status == 409

    def test_setup_environment_has_no_secrets(self):
        env = I.setup_environment({"PATH": "/usr/bin", "HOME": "/h", "LLAMA_SERVE_API_KEY": "k" * 40,
                                   "LLAMA_SERVE_PUBLIC_API_KEY": "p", "PYTHONPATH": "/x", "AI_SERVE_PORT": "8030"},
                                  uv_dir="/opt/uv")
        assert "LLAMA_SERVE_API_KEY" not in env and "LLAMA_SERVE_PUBLIC_API_KEY" not in env and "PYTHONPATH" not in env
        assert env["PATH"].startswith("/opt/uv") and env["AI_SERVE_URL"] == "http://127.0.0.1:8030"
