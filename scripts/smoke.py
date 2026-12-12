"""Smoke test of a running ai-serve: one real request per ability, as a fresh install should answer it (owner
2026-12-12: what was only tried on one machine -- the CPU-only set, OCR, speech -- checked on every run of the
smoke workflow, .github/workflows/smoke-cpu.yml). Standard library only.

    python3 scripts/smoke.py [--url http://127.0.0.1:8030] [--need chat,speech,transcribe,ocr]

An ability that isn't installed is skipped and said so, unless --need names it. Exit 1 when a check fails."""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OCR_PAGE = HERE / "tests" / "fixtures" / "smoke" / "ocr_page.png"     # synthetic: "Rechnung Nr. 2026-0417 ..."
SENTENCE = "Guten Morgen, heute scheint die Sonne."


class Skip(Exception):
    pass


def call(url, path, body=None, raw=None, ctype="application/json", timeout=900):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": ctype} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def get_json(url, path):
    return json.loads(call(url, path)[0])


def check_chat(url, state):
    rows = get_json(url, "/v1/llm/models").get("models") or []
    if not any(r.get("kind") == "chat" for r in rows):
        raise Skip("no language model")
    out = json.loads(call(url, "/v1/chat/completions", {
        "model": "default", "max_tokens": 30, "temperature": 0,
        "messages": [{"role": "user", "content": "Antworte nur mit einem Wort: Wie heißt die Hauptstadt von Frankreich?"}]})[0])
    text = out["choices"][0]["message"]["content"] or ""
    assert "paris" in text.lower(), f"answer without Paris: {text[:80]!r}"
    return f"{out.get('model')}: {text.strip()[:40]!r}"


def check_speech(url, state):
    engines = get_json(url, "/v1/audio/models")
    names = json.dumps(engines).lower()
    if "piper" not in names and "tts" not in names:
        raise Skip("no speech output")
    model = "piper" if "piper" in names else "default"
    wav, ctype = call(url, "/v1/audio/speech", {"model": model, "input": SENTENCE,
                                                "voice": "de_DE-thorsten-medium" if model == "piper" else "default",
                                                "language": "de", "response_format": "wav"})
    assert wav[:4] == b"RIFF" and len(wav) > 20_000, f"no WAV ({ctype}, {len(wav)} bytes)"
    state["wav"] = wav
    return f"{model}: {len(wav) // 1000} kB of WAV"


def check_transcribe(url, state):
    wav = state.get("wav")
    if wav is None:
        raise Skip("no speech to transcribe (speech output missing)")
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="s.wav"\r\n'
             f"Content-Type: audio/wav\r\n\r\n".encode() + wav + b"\r\n",
             f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\nde\r\n'.encode(),
             f"--{boundary}--\r\n".encode()]
    try:
        out, _ = call(url, "/v1/audio/transcriptions", raw=b"".join(parts),
                      ctype=f"multipart/form-data; boundary={boundary}")
    except urllib.error.HTTPError as e:
        if e.code in (404, 503):
            raise Skip(f"no transcription ({e.code})")
        raise
    text = json.loads(out).get("text", "")
    hits = [w for w in ("morgen", "sonne") if w in text.lower()]
    assert len(hits) == 2, f"spoken {SENTENCE!r}, heard {text!r}"
    return f"heard {text.strip()!r}"


def check_ocr(url, state):
    page = base64.b64encode(OCR_PAGE.read_bytes()).decode()
    try:
        out, _ = call(url, "/api/ocr", {"images_base64": [page], "mode": "content", "engine": "text"})
    except urllib.error.HTTPError as e:
        if e.code == 400 and b"install" in e.read():
            raise Skip("no text recognition plugin")
        raise
    text = json.loads(out).get("content") or ""
    assert "Rechnung" in text and "301,54" in text, f"read {text!r}"
    return f"read {text.splitlines()[0]!r}"


CHECKS = {"chat": check_chat, "speech": check_speech, "transcribe": check_transcribe, "ocr": check_ocr}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8030")
    ap.add_argument("--need", default="", help="comma-separated checks that must not be skipped")
    ap.add_argument("--wait", type=int, default=120, help="seconds to wait for the gateway to answer")
    a = ap.parse_args()
    need = {x.strip() for x in a.need.split(",") if x.strip()}
    for _ in range(a.wait):
        try:
            get_json(a.url, "/api/version")
            break
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    else:
        print(f"no gateway at {a.url}")
        return 1
    state, failed = {}, 0
    for name, check in CHECKS.items():
        t = time.time()
        try:
            note = check(a.url, state)
            print(f"ok    {name:<10} {time.time() - t:6.1f} s  {note}")
        except Skip as s:
            print(f"skip  {name:<10}           {s}")
            failed += name in need
        except Exception as e:                         # noqa: BLE001 -- every failure is reported, the rest still run
            body = e.read()[:300].decode(errors="replace") if isinstance(e, urllib.error.HTTPError) else ""
            print(f"FAIL  {name:<10} {time.time() - t:6.1f} s  {type(e).__name__}: {e} {body}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
