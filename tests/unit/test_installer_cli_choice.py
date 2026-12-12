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


def test_the_cpu_profile_installs_its_set_without_asking(monkeypatch):
    from installer import offers as O
    m = O.Machine("Linux", "x86_64", nvidia=True, gpus_mb=(24576,), ram_mb=65536, disk_free_gb=500)
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(""))      # not a terminal: nobody is asked
    monkeypatch.setattr(cli, "machine", lambda: m)
    monkeypatch.setattr(cli.S, "find_uv", lambda: "/usr/bin/uv")
    got = []
    monkeypatch.setattr(cli.S, "install", lambda picked, report, skip: got.append([o.id for o in picked]) or "")
    monkeypatch.setattr(cli, "gateway_port", lambda: 8030)
    cli.setup(None, True, True, profile="cpu")
    assert got == [["llm-gemma-e2b", "tts-piper", "stt-whisper", "ocr-text"]]
    with pytest.raises(ValueError, match="one of"):
        cli.setup(["tts-piper"], True, True, profile="cpu")
