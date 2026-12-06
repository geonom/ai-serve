"""installer/steps.py install(): one offer failing doesn't stop the others (2026-12-01, Mac test: a broken model download
ended the whole setup); the settings file gets what did install, and the end says what is missing and how to add it."""
import pytest

from installer import download
from installer import offers as O
from installer import steps as S

MAC = O.Machine("Darwin", "arm64", ram_mb=16384)


class Rec(S.Report):
    def __init__(self):
        self.lines = []

    def step(self, label):
        self.lines.append(f"== {label}")

    def log(self, text):
        self.lines.append(text)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "ENV_FILE", tmp_path / "ai-serve.local.env")
    monkeypatch.setattr(S, "HERE", tmp_path)
    calls = []

    def fake_download(repo, path, dest, report=None):
        calls.append(path)
        if "E4B" in path and not path.startswith("mmproj"):
            raise SystemExit(f"{dest.name}: download failed -- run the setup again to continue")

    monkeypatch.setattr(download, "hf_download", fake_download)
    monkeypatch.setattr(S, "setup_plugin", lambda offer, report: calls.append(offer.plugin))
    from installer import llamacpp
    monkeypatch.setattr(llamacpp, "check_existing", lambda runtimes, report=None: calls.append("llama.cpp checked"))
    return tmp_path, calls


def _pick(*ids):
    return [o for o in O.offers(MAC) if o.id in ids]


def test_a_failed_offer_does_not_stop_the_rest(setup):
    tmp, calls = setup
    r = Rec()
    msg = S.install(_pick("llm-gemma-e4b", "tts-piper", "stt-whisper"), r, skip_llamacpp=True)
    assert "ai-serve-piper" in calls and "ai-serve-stt" in calls       # the others still ran
    assert "Language model Gemma 4 E4B" in msg and "download failed" in msg
    assert "--offers llm-gemma-e4b" in msg                              # how to add it later
    env = (tmp / "ai-serve.local.env").read_text()
    assert "DEFAULT_CHAT_MODEL" not in env                              # its model isn't there


def test_all_installed_writes_the_chat_model(setup):
    tmp, _ = setup
    assert S.install(_pick("llm-gemma-12b", "tts-piper"), Rec(), skip_llamacpp=True) == ""
    assert "DEFAULT_CHAT_MODEL=gemma-4-12B-it-qat-UD-Q4_K_XL.gguf" in (tmp / "ai-serve.local.env").read_text()
