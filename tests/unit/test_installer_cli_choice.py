"""What the setup installs when it is told little (2026-12-06: `--offers "" --yes` without a terminal took the
suggestions for the machine and began ~35 GB of downloads nobody had asked for)."""
import io

import pytest

from installer import cli


@pytest.mark.parametrize("arg,ids", [(None, None), ("", []), (" ", []), ("tts-piper", ["tts-piper"]),
                                     ("tts-piper, stt-whisper", ["tts-piper", "stt-whisper"]), ("a,,b", ["a", "b"])])
def test_offers_argument(arg, ids):
    assert cli.offer_ids(arg) == ids


def test_nothing_chosen_and_nobody_to_ask_stops_before_anything(monkeypatch):
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(""))      # not a terminal
    called = []
    monkeypatch.setattr(cli, "choose", lambda m: called.append(m) or ["llm-gemma-12b"])
    def never(*a, **k):
        raise AssertionError("the test must never install anything")
    monkeypatch.setattr(cli.S, "install", never)
    monkeypatch.setattr(cli, "machine", lambda: never())
    with pytest.raises(SystemExit, match="--offers"):
        cli.setup(None, True, True)
    assert called == []
