"""Which version is this, for people (owner 2026-12-08: "keine Möglichkeit, eine Version im Dashboard zu sehen von
plugins oder von ai-serve selbst"): ai-serve's release and each installed plugin's state of its repository."""
import subprocess

from backend import release


def _git(d, *args):
    subprocess.run(["git", "-C", str(d), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@x", "GIT_AUTHOR_DATE": "2026-12-08T10:00:00",
                        "GIT_COMMITTER_DATE": "2026-12-08T10:00:00", "PATH": "/usr/bin:/bin"})


def _repo(tmp_path, tag=None):
    d = tmp_path / "repo"
    d.mkdir()
    _git(d, "init", "-q")
    (d / "a").write_text("x")
    _git(d, "add", "a")
    _git(d, "commit", "-q", "-m", "one")
    if tag:
        _git(d, "tag", tag)
    return d


def test_ai_serve_release_from_the_app_then_a_file_then_git(tmp_path, monkeypatch):
    monkeypatch.delenv("AI_SERVE_RELEASE", raising=False)
    assert release.release(tmp_path) == ""                                   # nothing to tell
    d = _repo(tmp_path, tag="v0.3.0-alpha.7")
    assert release.release(d) == "v0.3.0-alpha.7"                           # a tagged checkout
    (d / "RELEASE").write_text("v0.3.0-alpha.8\n")
    assert release.release(d) == "v0.3.0-alpha.8"                           # written by the image build
    monkeypatch.setenv("AI_SERVE_RELEASE", "v0.3.0-alpha.9 (abc1234)")
    assert release.release(d) == "v0.3.0-alpha.9 (abc1234)"                 # the Mac app says
    monkeypatch.setenv("AI_SERVE_RELEASE", "<script>")
    assert release.release(d) == "v0.3.0-alpha.8"                           # odd values aren't shown


def test_a_plugins_version_is_its_tag_or_its_commit_and_date(tmp_path):
    d = _repo(tmp_path)
    v = release.folder_version(d)
    assert v["tag"] is None and len(v["commit"]) >= 7 and v["date"] == "2026-12-08"
    _git(d, "tag", "v1.2.0")
    release._cache.clear()
    assert release.folder_version(d)["tag"] == "v1.2.0"
    assert release.folder_version(tmp_path / "nothing") is None             # not a git folder: no version
