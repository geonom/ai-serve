"""`./ai-serve plugin add` (installer/cli.py plugin_add): a clone is started by ai-serve only after the owner's yes --
also one without setup.sh, whose start command is code from the internet as well (security review 2026-12-09)."""
import json

import pytest

from installer import cli
from installer import plugins as P

GOOD = {"id": "kokoro", "name": "Kokoro", "command": ["./run.sh"], "port": 8077, "match": ["kokoro"],
        "ui": False, "identity": "none", "provides": {"tts": {"catalog": "/v1/engines", "generate": "/v1/generate"}}}


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    def clone(url, dest):
        dest.mkdir()
        (dest / "run.sh").write_text("#!/bin/sh\n")
        (dest / "run.sh").chmod(0o755)
        (dest / "llama-serve.service.json").write_text(json.dumps(GOOD))
    real_add = P.add
    monkeypatch.setattr(cli.P, "add", lambda url, d, name=None: real_add(url, tmp_path, name, clone))
    return tmp_path


@pytest.mark.parametrize("answer", [True, False])
def test_without_setup_it_asks_before_ai_serve_may_start_it(plugins, monkeypatch, capsys, answer):
    asked = []
    monkeypatch.setattr(cli, "ask", lambda q, default=False: asked.append(q) or answer)
    cli.plugin_add("https://github.com/x/kokoro-plugin", None, yes=False)
    assert asked and "./run.sh" in capsys.readouterr().out
    assert P.is_set_up(plugins / "kokoro-plugin") is answer


def test_yes_confirms_it_without_asking(plugins, monkeypatch):
    monkeypatch.setattr(cli, "ask", lambda *a, **k: pytest.fail("asked although --yes"))
    cli.plugin_add("https://github.com/x/kokoro-plugin", None, yes=True)
    assert P.is_set_up(plugins / "kokoro-plugin")
