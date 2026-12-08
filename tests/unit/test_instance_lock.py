"""One ai-serve per user on a machine (owner 2026-12-08, after the Mac test with the app and a checkout side by side:
ports, plugins and memory got mixed up). The running gateway holds a lock file and writes there which folder and port
it serves; another installation's gateway doesn't start -- unless AI_SERVE_MULTI=1 (for development)."""
import json

from backend import instance_lock as L


def test_the_first_one_holds_it_and_says_where_it_runs(tmp_path):
    lock = tmp_path / "running"
    held = L.acquire(lock, home="/a/ai-serve", port=8030)
    assert held.ok and held.other is None
    info = json.loads(lock.read_text())
    assert info["home"] == "/a/ai-serve" and info["port"] == 8030 and info["pid"] > 0
    held.release()


def test_another_installation_is_refused_and_told_which_one_runs(tmp_path):
    lock = tmp_path / "running"
    first = L.acquire(lock, home="/a/ai-serve", port=8030)
    second = L.acquire(lock, home="/b/ai-serve", port=8031)
    assert not second.ok and second.other["home"] == "/a/ai-serve" and second.other["port"] == 8030
    assert "/a/ai-serve" in L.refusal(second.other) and "AI_SERVE_MULTI=1" in L.refusal(second.other)
    assert L.running_other(lock, home="/b/ai-serve")["home"] == "/a/ai-serve"
    assert L.running_other(lock, home="/a/ai-serve") is None            # itself is no "other"
    first.release()
    assert L.running_other(lock, home="/b/ai-serve") is None            # gone: nobody holds it
    assert L.acquire(lock, home="/b/ai-serve", port=8031).ok


def test_a_stale_file_without_a_holder_counts_as_free(tmp_path):
    lock = tmp_path / "running"
    lock.write_text(json.dumps({"home": "/gone", "port": 8030, "pid": 999999}))
    assert L.running_other(lock, home="/b") is None and L.acquire(lock, home="/b", port=8030).ok


def test_the_development_switch_lets_a_second_one_run(tmp_path, monkeypatch):
    lock = tmp_path / "running"
    first = L.acquire(lock, home="/a", port=8030)
    monkeypatch.setenv("AI_SERVE_MULTI", "1")
    second = L.acquire(lock, home="/b", port=8031)
    assert second.ok and second.other["home"] == "/a"                   # allowed, and it still knows
    first.release()
