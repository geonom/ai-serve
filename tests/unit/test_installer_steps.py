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


# --- what the person waiting sees (owner's Mac test 2026-12-08: Whisper and Iris showed nothing for minutes) ---

def test_a_failed_offer_is_reported_as_failed_not_as_done(setup):
    failed = []

    class R(Rec):
        def fail(self, label, msg):
            failed.append((label, msg))
    S.install(_pick("llm-gemma-e4b", "tts-piper"), R(), skip_llamacpp=True)
    assert [lab for lab, _ in failed] == ["Language model Gemma 4 E4B (also reads images)"]


def test_growth_counts_what_lands_in_watched_folders(tmp_path):
    a, b = tmp_path / "plugin", tmp_path / "cache"
    a.mkdir()
    (a / "old.bin").write_bytes(b"x" * 100)                 # there before: not counted
    g = S.Growth([a, b])                                    # b doesn't exist yet: fine
    (a / "new.bin").write_bytes(b"x" * 300)
    b.mkdir()
    (b / "blob.incomplete").write_bytes(b"x" * 200)         # a download in progress counts too
    (b / "link").symlink_to(b / "blob.incomplete")          # a cache's link to its blob counts once
    assert g.grown() == 500


def test_a_plugin_setup_reports_an_estimated_bar_while_it_runs(tmp_path, monkeypatch):
    bars = []

    class R(Rec):
        def progress(self, label, done, total, estimated=False):
            bars.append((done, total, estimated))
    script = tmp_path / "slow.sh"
    script.write_text("for i in 1 2 3 4; do head -c 400000 /dev/zero > part$i.bin; sleep 0.4; done\n")
    S.run(["bash", str(script)], tmp_path, R(), watch=S.estimate([tmp_path], R.progress.__get__(R()), "Whisper",
                                                                   total=2_000_000), every=0.2)
    assert bars and all(est for _, _, est in bars)
    assert any(0 < d < 1_600_001 for d, _, _ in bars) and bars[-1][0] >= 1_200_000
    assert all(t == 2_000_000 for _, t, _ in bars)


def test_the_estimate_never_runs_past_its_own_end(tmp_path):
    seen = []
    w = S.estimate([tmp_path], lambda lab, d, t, estimated=False: seen.append((d, t)), "x", total=100)
    (tmp_path / "big").write_bytes(b"x" * 250)
    w()
    assert seen[-1] == (250, 250)                            # more than announced: the end moves, never 250 of 100
