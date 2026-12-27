"""A reference voice is loudness-normalised once, not on every call (owner 2026-12-19: "aufbereitete gespeicherte
Referenzstimmen"). Each speech call ran ffmpeg on the clip -- part of ~0.5 s the gateway added to a short OmniVoice
phrase on the RTX 4060 Ti. Kept in memory only, and only for lasting clips (voices/, the voice library); a clip a
caller uploads for one call is normalised for that call and kept nowhere."""
import base64
import os

from backend.routers import media


def _clip(path, data=b"RIFF" + b"\0" * 4000):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def _fake_ffmpeg(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        with open(cmd[-1], "wb") as f:
            f.write(b"RIFF" + b"N" * 3000)            # the "normalised" clip
        return type("R", (), {"returncode": 0, "stderr": b""})()
    monkeypatch.setattr(media.subprocess, "run", run)
    media._REFERENCE_CACHE.clear()
    return calls


def test_a_lasting_clip_is_normalised_once(tmp_path, monkeypatch):
    calls = _fake_ffmpeg(monkeypatch)
    monkeypatch.setattr(media, "_VOICES_DIR", str(tmp_path / "voices"))
    clip = _clip(tmp_path / "voices" / "casting" / "warm_de.wav")
    first = media._reference_b64(clip)
    second = media._reference_b64(clip)
    assert first == second == base64.b64encode(b"RIFF" + b"N" * 3000).decode()
    assert len(calls) == 1


def test_a_changed_clip_is_normalised_again(tmp_path, monkeypatch):
    calls = _fake_ffmpeg(monkeypatch)
    monkeypatch.setattr(media, "_VOICES_DIR", str(tmp_path / "voices"))
    clip = _clip(tmp_path / "voices" / "a.wav")
    media._reference_b64(clip)
    _clip(tmp_path / "voices" / "a.wav", b"RIFF" + b"\1" * 5000)          # re-recorded: other size
    media._reference_b64(clip)
    assert len(calls) == 2


def test_a_one_off_upload_is_not_kept(tmp_path, monkeypatch):
    calls = _fake_ffmpeg(monkeypatch)
    monkeypatch.setattr(media, "_VOICES_DIR", str(tmp_path / "voices"))
    monkeypatch.setattr(media, "VOICE_LIBRARY_DIR", str(tmp_path / "voice_library"))
    upload = _clip(tmp_path / "tmp" / "upload.wav")
    media._reference_b64(upload)
    media._reference_b64(upload)
    assert len(calls) == 2 and not media._REFERENCE_CACHE
    assert not any(os.path.exists(c[-1]) for c in calls)                   # its normalised temp file is gone


def test_a_failed_normalisation_sends_the_clip_as_it_is(tmp_path, monkeypatch):
    def broken(cmd, **kw):
        return type("R", (), {"returncode": 1, "stderr": b"no ffmpeg"})()
    monkeypatch.setattr(media.subprocess, "run", broken)
    media._REFERENCE_CACHE.clear()
    monkeypatch.setattr(media, "_VOICES_DIR", str(tmp_path / "voices"))
    clip = _clip(tmp_path / "voices" / "b.wav")
    assert media._reference_b64(clip) == base64.b64encode(open(clip, "rb").read()).decode()
