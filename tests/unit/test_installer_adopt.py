"""Moving an existing plugin folder onto its own repository (installer/plugins.py adopt, step A4, owner 2026-12-03).

Until 2026-12-03 the plugins came bundled under plugins/<x>-serve in ai-serve's repository; now each has a repository
of its own (ai-serve-<kind>). A `git pull` of ai-serve removes their code from plugins/, but leaves what was never
tracked: venvs, downloaded models, ComfyUI, data. `adopt` turns such a folder, in place, into a clone of the plugin's
repository -- the code comes back, everything else stays. Rules:
- only a folder that isn't a git checkout already, inside the plugins folder, with a URL `plugin add` accepts;
- untracked files (venvs, models, data) are kept;
- after it, the folder must hold a valid manifest (as `plugin add` checks);
- legacy folders are found by the official entries' `legacy_folder`: needing adoption when the code is gone."""
import json
import subprocess

import pytest

from backend.plugins import sources as S
from installer import plugins as P

MANIFEST = {"id": "demo-plugin", "name": "Demo", "port": 8199, "command": ["./run.sh"], "match": ["run.sh"],
            "provides": {"translate": {"catalog": "/v1/catalog", "translate": "/v1/translate"}}}


def git(*a, cwd):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def upstream(tmp_path):
    """A real repository standing in for github.com/geonom/ai-serve-<kind>."""
    up = tmp_path / "upstream"
    up.mkdir()
    (up / "llama-serve.service.json").write_text(json.dumps(MANIFEST))
    (up / "run.sh").write_text("#!/bin/sh\necho new\n")
    (up / "run.sh").chmod(0o755)
    (up / "app.py").write_text("NEW = True\n")
    git("init", "-q", "-b", "main", cwd=up)
    git("add", "-A", cwd=up)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x", cwd=up)
    return up


def leftover(tmp_path):
    """What a `git pull` of ai-serve left of plugins/demo-serve: no code, but its venv, models and data."""
    d = tmp_path / "plugins" / "demo-serve"
    (d / ".venv" / "bin").mkdir(parents=True)
    (d / ".venv" / "bin" / "python").write_text("venv")
    (d / "models").mkdir()
    (d / "models" / "big.gguf").write_text("weights")
    (d / "app.py").write_text("OLD = True\n")          # an old copy of a tracked file: replaced by the repository's
    return d


def test_adopt_brings_the_code_back_and_keeps_the_rest(tmp_path, upstream):
    d = leftover(tmp_path)
    info = P._adopt_into(f"file://{upstream}", d)
    assert info["id"] == "demo-plugin"
    assert (d / "llama-serve.service.json").is_file() and (d / ".git").is_dir()
    assert (d / "app.py").read_text() == "NEW = True\n"
    assert (d / ".venv" / "bin" / "python").read_text() == "venv" and (d / "models" / "big.gguf").read_text() == "weights"


@pytest.mark.parametrize("branch", ["main", "master"])
def test_an_adopted_folder_updates_with_a_plain_git_pull(tmp_path, upstream, branch):
    """2026-12-03, Mac: adopted folders had no upstream branch, so `git pull` failed -- the update path adopt promises.
    The local branch is named and tracks the repository's default branch, whatever it is called."""
    if branch != "main":
        git("branch", "-m", "main", branch, cwd=upstream)
    d = leftover(tmp_path)
    P._adopt_into(f"file://{upstream}", d)
    (upstream / "app.py").write_text("NEWER = True\n")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "y", cwd=upstream)
    git("pull", "-q", cwd=d)
    assert (d / "app.py").read_text() == "NEWER = True\n"
    head = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=d, capture_output=True, text=True)
    assert head.stdout.strip() == branch


def test_adopt_checks_url_and_folder(tmp_path):
    d = leftover(tmp_path)
    with pytest.raises(P.PluginError):
        P.adopt("file:///etc", d, tmp_path / "plugins")                    # only remote repositories
    with pytest.raises(P.PluginError):
        P.adopt("https://example.org/a/b", tmp_path / "elsewhere", tmp_path / "plugins")   # not in plugins/
    with pytest.raises(P.PluginError):
        P.adopt("https://example.org/a/b", tmp_path / "plugins" / "missing", tmp_path / "plugins")
    (d / ".git").mkdir()
    with pytest.raises(P.PluginError) as e:
        P.adopt("https://example.org/a/b", d, tmp_path / "plugins")        # a checkout already: never touched
    assert "git" in str(e.value)


def test_adopt_without_a_valid_manifest_says_so(tmp_path, upstream):
    (upstream / "llama-serve.service.json").write_text("{}")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "broken", cwd=upstream)
    d = leftover(tmp_path)
    with pytest.raises(P.PluginError) as e:
        P._adopt_into(f"file://{upstream}", d)
    assert "manifest" in str(e.value)
    assert (d / "models" / "big.gguf").exists()                              # nothing of the owner's removed


def test_legacy_folders(tmp_path):
    srcs, _ = S.load(None)
    plugins = tmp_path / "plugins"
    gone = plugins / "tts-serve"                       # code removed by a pull: needs adopting
    (gone / ".venv").mkdir(parents=True)
    still = plugins / "image-serve"                    # still the bundled copy: may be adopted
    still.mkdir(parents=True)
    (still / "llama-serve.service.json").write_text("{}")
    done = plugins / "stt-serve"                       # adopted already (a git checkout)
    (done / ".git").mkdir(parents=True)
    rows = {r["folder"]: r for r in P.legacy_folders(plugins, srcs)}
    assert rows["tts-serve"]["state"] == "code_missing" and rows["tts-serve"]["repo"].endswith("/ai-serve-tts")
    assert rows["image-serve"]["state"] == "bundled"
    assert "stt-serve" not in rows and "sd-serve" not in rows


def test_start_says_which_plugins_lost_their_code(tmp_path, monkeypatch, capsys):
    from installer import cli
    monkeypatch.setattr(cli, "HERE", tmp_path)
    (tmp_path / "plugins" / "image-serve" / "ComfyUI").mkdir(parents=True)    # a pull took its code
    cli.legacy_hint()
    out = capsys.readouterr().out
    assert "plugins/image-serve" in out and "ai-serve-image" in out and "./ai-serve plugin adopt --all" in out
    (tmp_path / "plugins" / "image-serve" / "llama-serve.service.json").write_text("{}")   # still bundled: quiet
    cli.legacy_hint()
    assert capsys.readouterr().out == ""
    cli.plugin_adopt(None, False, False)                                                   # lists, adopts nothing
    assert "still the bundled copy" in capsys.readouterr().out
    with pytest.raises(P.PluginError):
        cli.plugin_adopt("nope", False, False)
