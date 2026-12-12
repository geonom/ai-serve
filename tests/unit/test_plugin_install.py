"""Installing a plugin by a click (backend/plugins/install.py, pure) -- step B2 (owner 2026-12-03, TODO.md).

Threat model: installing runs someone else's code (the plugin's setup.sh) as the owner. So:
- only the owner, at home: requests from this machine or the owner's own devices -- never with only the API key,
  never for someone an app acts for;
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

    @pytest.mark.parametrize("reason", ["API key", "open path (own credential)", "", None])
    def test_others_never(self, reason):
        assert I.refusal(reason, {})

    def test_never_for_someone_an_app_acts_for(self, monkeypatch):
        monkeypatch.setattr(I, "DELEGATED_HEADERS", ["x-acting-for"])
        assert "only possible for the owner" in I.refusal("this machine", {"X-Acting-For": "someone"})
        assert I.refusal("this machine", {"X-Other": "x"}) is None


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
                                   "PYTHONPATH": "/x", "AI_SERVE_PORT": "8030"},
                                  uv_dir="/opt/uv")
        assert "LLAMA_SERVE_API_KEY" not in env and "PYTHONPATH" not in env
        assert env["PATH"].startswith("/opt/uv") and env["AI_SERVE_URL"] == "http://127.0.0.1:8030"


class TestAShakyConnection:
    """Owner 2026-12-12, on a train: clones and setups failed on timeouts, and the dashboard offered nothing but the
    error. Now a network failure is told apart, waits for the network and goes on; any failure can be tried again."""

    @pytest.mark.parametrize("text", [
        "error: Request failed after 3 retries in 47.1s\n  cause: Failed to fetch: https://pypi.org/simple/uvicorn/\n"
        "  cause: client error (Connect)\n  cause: operation timed out",
        "Schwerwiegend: konnte nicht auf 'https://github.com/searxng/searxng.git/' zugreifen: Error in the HTTP2 "
        "framing layer",
        "fatal: unable to access 'https://github.com/x/y/': Could not resolve host: github.com",
        "curl: (6) Could not resolve host: huggingface.co", "Temporary failure in name resolution",
        "ConnectionResetError: [Errno 104] Connection reset by peer", "fetch-pack: unexpected disconnect while reading",
        "urllib.error.URLError: <urlopen error [Errno 101] Network is unreachable>"])
    def test_network_failures_are_recognised(self, text):
        assert I.network_problem(text)

    @pytest.mark.parametrize("text", ["setup.sh ended with 3", "ModuleNotFoundError: No module named 'torch'",
                                      "remote: Repository not found.", "No space left on device", ""])
    def test_other_failures_are_not(self, text):
        assert not I.network_problem(text)

    def test_setup_waits_longer_and_retries_more_on_its_downloads(self):
        env = I.setup_environment({"PATH": "/usr/bin", "HOME": "/h"})
        assert int(env["UV_HTTP_TIMEOUT"]) >= 120 and int(env["UV_HTTP_RETRIES"]) >= 5
        assert I.setup_environment({"PATH": "/usr/bin", "UV_HTTP_TIMEOUT": "7"})["UV_HTTP_TIMEOUT"] == "7"
        assert "GIT_CONFIG_COUNT" not in env

    def test_a_setup_tried_again_after_a_network_failure_fetches_git_over_http1(self):
        env = I.setup_environment({"PATH": "/usr/bin"}, attempt=2)
        n = int(env["GIT_CONFIG_COUNT"])
        assert ("http.version", "HTTP/1.1") in [(env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"])
                                                for i in range(n)]

    @pytest.mark.parametrize("a,b", [("cloning", "waiting_for_network"), ("setting_up", "waiting_for_network"),
                                     ("waiting_for_network", "cloning"), ("waiting_for_network", "setting_up"),
                                     ("waiting_for_network", "failed"), ("waiting_for_network", "cancelled"),
                                     ("failed", "cloning"), ("failed", "setting_up")])
    def test_steps(self, a, b):
        assert I.advance(a, b) == b


class TestSettingUpAFolderThatIsHere:
    """Owner 2026-12-09: a plugin cloned but not confirmed (declined, or the gateway restarted meanwhile) could only be
    deleted and added again -- the dashboard offered no way to confirm it later, and {"id"} answered "installed
    already". Now such a folder gets its plan again and waits for the yes; nothing is cloned."""
    SRC = S.PluginSource(id="my-plugin", name="My plugin", repo="https://example.org/me/my-plugin",
                         manifest_id="my-plugin", capabilities=("tts",), setup_args=("--models", "a"))

    def test_folders_waiting_are_the_plugins_folders_children_not_set_up(self):
        rows = [("my-plugin", "/p/my-plugin", False), ("ok", "/p/ok", True), ("elsewhere", "/q/elsewhere", False)]
        assert I.waiting_folders(rows, "/p") == {"my-plugin": "my-plugin"}

    def test_by_folder(self):
        tg = I.resume_target({"folder": "added-by-url"}, {"added-by-url": "kokoro"}, [self.SRC])
        assert (tg.folder, tg.resume, tg.source, tg.url) == ("added-by-url", True, None, "")

    def test_by_id_of_a_listed_plugin_its_list_entry_comes_along(self):
        tg = I.resume_target({"id": "my-plugin"}, {"my-plugin": "my-plugin"}, [self.SRC])
        assert (tg.folder, tg.resume, tg.source, tg.setup_args) == ("my-plugin", True, self.SRC, ("--models", "a"))

    def test_an_id_or_url_not_waiting_takes_the_normal_way(self):
        assert I.resume_target({"id": "my-plugin"}, {}, [self.SRC]) is None
        assert I.resume_target({"url": "https://example.org/x/y"}, {"y": "y"}, [self.SRC]) is None

    @pytest.mark.parametrize("folder", ["nope", "../etc", "", 5, None])
    def test_a_folder_not_waiting_is_refused(self, folder):
        with pytest.raises(I.InstallError) as e:
            I.resume_target({"folder": folder}, {"added-by-url": "kokoro"}, [self.SRC])
        assert e.value.status == 404


def test_the_plan_recommends_checking_the_repository_first():
    """Owner 2026-12-09: once installed, a plugin can reach whatever the owner's account can -- the protection is the
    owner's look at it beforehand; recommend that (or having an assistant such as Claude review it), with and
    without setup.sh."""
    src = S.PluginSource(id="x", name="X", repo="https://example.org/me/x", manifest_id="x", capabilities=("tts",))
    for setup in (True, False):
        w = I.plan(I.Target("x", src.repo, None, ()), {"dir": "/p/x", "setup": setup, "command": ["./run.sh"]})["warning"]
        assert "everything your account can" in w and "Claude" in w, w
