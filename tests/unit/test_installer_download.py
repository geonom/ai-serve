"""installer/download.py -- downloads that carry on where they broke off (2026-12-01: on a Mac the 4.7 GB Gemma broke
after ~600 MB with a TimeoutError, the whole setup stopped and the next run began again from zero). Against a real
HTTP server on loopback that can drop the connection, ignore Range or answer 416."""
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from installer import download as D

DATA = bytes(range(256)) * 4096          # 1 MiB
SHA = hashlib.sha256(DATA).hexdigest()


class Server:
    """drops: how many responses end early (after `cut` bytes); ranges: whether Range is honoured."""

    def __init__(self, drops=0, cut=300_000, ranges=True, data=DATA):
        self.drops, self.cut, self.ranges, self.data, self.seen = drops, cut, ranges, data, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                outer.seen.append(rng)
                if self.path != "/f.gguf":
                    self.send_response(404)
                    self.end_headers()
                    return
                start = int(rng.split("=")[1].split("-")[0]) if rng and outer.ranges else 0
                if start >= len(outer.data) and rng:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(outer.data)}")
                    self.end_headers()
                    return
                body = outer.data[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{len(outer.data) - 1}/{len(outer.data)}")
                self.end_headers()
                if outer.drops > 0:
                    outer.drops -= 1
                    self.wfile.write(body[:outer.cut])
                    self.wfile.flush()
                    self.connection.close()     # the connection breaks off mid-file
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/f.gguf"

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    made = []

    def make(**kw):
        made.append(Server(**kw))
        return made[-1]
    yield make
    for s in made:
        s.close()


def _fetch(url, dest, sha=SHA, **kw):
    D.fetch(url, dest, sha, dest.name, report=Quiet(), sleep=lambda s: None, **kw)


class Quiet:
    def progress(self, *a):
        pass

    def log(self, *a):
        pass


def test_a_broken_connection_is_resumed_with_range(server, tmp_path):
    s = server(drops=2)
    dest = tmp_path / "m.gguf"
    _fetch(s.url, dest)
    assert dest.read_bytes() == DATA
    assert s.seen[0] is None and s.seen[1] == "bytes=300000-" and s.seen[2] == "bytes=600000-"
    assert not (tmp_path / ".part-m.gguf").exists()


def test_gives_up_only_after_attempts_without_progress(server, tmp_path):
    """Every attempt that brings bytes resets the count: 12 drops of 50 KB each still finish with 3 retries allowed."""
    s = server(drops=12, cut=50_000)
    _fetch(s.url, tmp_path / "m.gguf", retries=3)
    assert (tmp_path / "m.gguf").read_bytes() == DATA


def test_no_progress_stops_and_keeps_the_part_for_the_next_run(server, tmp_path):
    s = server(drops=100, cut=0)
    part = tmp_path / ".part-m.gguf"
    part.write_bytes(DATA[:1000])
    with pytest.raises(SystemExit) as e:
        _fetch(s.url, tmp_path / "m.gguf", retries=2)
    assert "again" in str(e.value)                      # tells the person a new run carries on
    assert part.read_bytes() == DATA[:1000] and not (tmp_path / "m.gguf").exists()


def test_a_new_run_carries_on_from_the_part(server, tmp_path):
    s = server()
    (tmp_path / ".part-m.gguf").write_bytes(DATA[:700_000])
    _fetch(s.url, tmp_path / "m.gguf")
    assert (tmp_path / "m.gguf").read_bytes() == DATA and s.seen == ["bytes=700000-"]


def test_a_server_ignoring_range_starts_over(server, tmp_path):
    s = server(ranges=False)
    (tmp_path / ".part-m.gguf").write_bytes(b"x" * 500)
    _fetch(s.url, tmp_path / "m.gguf")
    assert (tmp_path / "m.gguf").read_bytes() == DATA


def test_a_complete_part_is_only_checked(server, tmp_path):
    s = server()
    (tmp_path / ".part-m.gguf").write_bytes(DATA)
    _fetch(s.url, tmp_path / "m.gguf")
    assert (tmp_path / "m.gguf").read_bytes() == DATA and s.seen == [f"bytes={len(DATA)}-"]


def test_a_wrong_checksum_installs_nothing_and_drops_the_part(server, tmp_path):
    s = server()
    with pytest.raises(SystemExit) as e:
        _fetch(s.url, tmp_path / "m.gguf", sha="0" * 64)
    assert "checksum" in str(e.value)
    assert not (tmp_path / "m.gguf").exists() and not (tmp_path / ".part-m.gguf").exists()


def test_a_missing_file_is_not_retried(server, tmp_path):
    s = server()
    with pytest.raises(SystemExit) as e:
        _fetch(s.url.replace("f.gguf", "nope.gguf"), tmp_path / "m.gguf", retries=5)
    assert "404" in str(e.value) and len(s.seen) == 1


def test_github_token_only_for_githubs_api(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert D.github_auth("https://api.github.com/repos/a/b/releases/tags/x") is None
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    assert D.github_auth("https://api.github.com/repos/a/b/releases/tags/x") == "Bearer tok"
    for url in ("http://api.github.com/repos/a/b", "https://api.github.com.evil.example/x",
                "https://github.com/a/b/releases/download/x/y", "https://huggingface.co/api/models/a/b",
                "https://api.github.com:8443/x", "https://user@evil.example/?https://api.github.com/"):
        assert D.github_auth(url) is None, url
