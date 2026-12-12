"""installer/plugins.py -- `./ai-serve plugin add <git-url>`: only remote repositories, a plain folder name, nothing
overwritten, the manifest checked before the plugin counts."""
import json

import pytest
from pathlib import Path

from installer import plugins as p


@pytest.mark.parametrize("url", ["https://github.com/someone/my-plugin", "https://github.com/someone/my-plugin.git",
                                 "https://git.example.org:8443/group/sub/repo", "git@github.com:someone/repo.git",
                                 "ssh://git@host.example/owner/repo.git"])
def test_good_urls(url):
    assert p.check_url(url) == url


@pytest.mark.parametrize("url", ["", "/home/me/repo", "./repo", "~/repo", "file:///etc", "file://host/x",
                                 "--upload-pack=touch /tmp/x", "-c core.sshCommand=x", "https://github.com/a/b c",
                                 "https://github.com/a/../b", "ext::sh -c touch% /tmp/pwned", "http://github.com/a/b",
                                 "https://github.com/a/b\n", "ftp://host/repo"])
def test_refused_urls(url):
    with pytest.raises(p.PluginError):
        p.check_url(url)


@pytest.mark.parametrize("url", ["git@-oProxyCommand:owner/repo", "ssh://git@-host/owner/repo", "ssh://-git@host/o/r",
                                 "git@.host:owner/repo", "https://-host.example/owner/repo",
                                 "https://.host.example/owner/repo"])
def test_a_host_or_user_that_could_read_as_an_option_is_refused(url):
    """Security review 2026-12-09: the host (and user) parts may start with "-" -- `git@-oProxyCommand…` would be an
    ssh option. Modern git refuses such hosts itself; the check no longer relies on that: host and user start with a
    letter or digit."""
    with pytest.raises(p.PluginError):
        p.check_url(url)


def test_names():
    assert p.name_for("https://github.com/someone/My-Plugin.git") == "my-plugin"
    assert p.name_for("git@github.com:someone/repo.git", name="other") == "other"
    with pytest.raises(p.PluginError):
        p.name_for("https://github.com/someone/repo", name="../evil")


def _fake_clone(manifest):
    def clone(url, dest):
        dest.mkdir()
        (dest / "run.sh").write_text("#!/bin/sh\n")
        (dest / "run.sh").chmod(0o755)
        if manifest is not None:
            (dest / "llama-serve.service.json").write_text(json.dumps(manifest))
    return clone


GOOD = {"id": "kokoro", "name": "Kokoro", "command": ["./run.sh"], "port": 8077, "match": ["kokoro"],
        "ui": False, "identity": "none", "provides": {"tts": {"catalog": "/v1/engines", "generate": "/v1/generate"}}}


def test_add_checks_the_manifest(tmp_path):
    info = p.add("https://github.com/x/kokoro-plugin", tmp_path, clone=_fake_clone(GOOD))
    assert (info["id"], info["provides"], info["setup"]) == ("kokoro", ["tts"], False)
    assert (tmp_path / "kokoro-plugin" / "llama-serve.service.json").is_file()
    with pytest.raises(p.PluginError):     # never over an existing folder
        p.add("https://github.com/x/kokoro-plugin", tmp_path, clone=_fake_clone(GOOD))


def test_every_clone_waits_for_the_owners_yes_also_without_setup(tmp_path):
    """Security review 2026-12-09: a clone without setup.sh counted as set up at once, so its start command ran when
    its ability was needed -- code from the internet without the owner's yes."""
    p.add("https://github.com/x/kokoro-plugin", tmp_path, clone=_fake_clone(GOOD))
    assert not p.is_set_up(tmp_path / "kokoro-plugin")


def test_a_clone_without_valid_manifest_is_removed_again(tmp_path):
    with pytest.raises(p.PluginError):
        p.add("https://github.com/x/not-a-plugin", tmp_path, clone=_fake_clone(None))
    assert not (tmp_path / "not-a-plugin").exists()
    with pytest.raises(p.PluginError):
        p.add("https://github.com/x/bad", tmp_path, clone=_fake_clone({**GOOD, "command": ["/bin/sh"]}))
    assert not (tmp_path / "bad").exists()


def test_listing(tmp_path):
    p.add("https://github.com/x/kokoro-plugin", tmp_path, clone=_fake_clone(GOOD))
    (tmp_path / "junk").mkdir()
    rows = {r["dir"].rsplit("/", 1)[-1]: r for r in p.listing(tmp_path)}
    assert rows["kokoro-plugin"]["id"] == "kokoro" and "error" in rows["junk"]


# --- a shaky connection (owner 2026-12-12, on a train: git clone failed once with exit 128, nothing to do but click
# Install again) ---------------------------------------------------------------------------------------------------

class _Run:
    """Stands in for subprocess.run: answers from a list of (returncode, stderr); a failing attempt may leave a
    half-made folder behind, as git can."""

    def __init__(self, answers, leave_folder=False):
        self.answers, self.calls, self.leave = list(answers), [], leave_folder

    def __call__(self, cmd, **kw):
        import subprocess
        self.calls.append(cmd)
        code, err = self.answers.pop(0)
        if code and self.leave:
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        if code == 0:
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, code, "", err)


def test_a_clone_is_tried_again_after_a_network_error(tmp_path):
    from installer.plugins import clone_with_retries
    run, waits = _Run([(128, "fatal: unable to access 'https://github.com/x/y/': Could not resolve host: github.com"),
                       (128, "error: RPC failed; curl 16 Error in the HTTP2 framing layer"), (0, "")]), []
    clone_with_retries("https://github.com/x/y", tmp_path / "y", run=run, sleep=waits.append)
    assert len(run.calls) == 3 and len(waits) == 2 and waits[0] < waits[1]
    assert "http.version=HTTP/1.1" not in " ".join(run.calls[1])
    assert "http.version=HTTP/1.1" in " ".join(run.calls[2])        # after an HTTP/2 error: HTTP/1.1
    assert run.calls[2][-2:] == ["https://github.com/x/y", str(tmp_path / "y")] and "--" in run.calls[2]


def test_a_clone_that_fails_for_another_reason_is_not_repeated(tmp_path):
    from installer.plugins import PluginError, clone_with_retries
    run = _Run([(128, "remote: Repository not found.\nfatal: repository 'https://github.com/x/y/' not found")])
    with pytest.raises(PluginError) as e:
        clone_with_retries("https://github.com/x/y", tmp_path / "y", run=run, sleep=lambda s: None)
    assert len(run.calls) == 1 and "not found" in str(e.value) and not e.value.network


def test_a_clone_gives_up_with_gits_own_message_and_leaves_no_half_folder(tmp_path):
    from installer.plugins import CLONE_ATTEMPTS, PluginError, clone_with_retries
    run = _Run([(128, "fatal: unable to access: Operation timed out")] * CLONE_ATTEMPTS, leave_folder=True)
    with pytest.raises(PluginError) as e:
        clone_with_retries("https://github.com/x/y", tmp_path / "y", run=run, sleep=lambda s: None)
    assert e.value.network and "timed out" in str(e.value) and f"{CLONE_ATTEMPTS} attempts" in str(e.value)
    assert not (tmp_path / "y").exists()


def test_a_folder_that_was_there_before_is_never_removed(tmp_path):
    from installer.plugins import PluginError, clone_with_retries
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / "mine.txt").write_text("keep")
    run = _Run([(128, "fatal: destination path 'y' already exists and is not an empty directory.")])
    with pytest.raises(PluginError):
        clone_with_retries("https://github.com/x/y", tmp_path / "y", run=run, sleep=lambda s: None)
    assert (tmp_path / "y" / "mine.txt").read_text() == "keep"
