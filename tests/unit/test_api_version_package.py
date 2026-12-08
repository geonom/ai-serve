"""/api/version says how ai-serve was installed (AI_SERVE_PACKAGE, set by the Mac app): the dashboard's "isn't running"
banner points Mac app users to the menu bar icon and everyone else to ./ai-serve start (owner's Mac test 2026-12-08:
the banner named the terminal command to people without a terminal, and the icon to Linux, which has none)."""
from fastapi.testclient import TestClient


def _version(monkeypatch, value):
    from backend.main import app
    if value is None:
        monkeypatch.delenv("AI_SERVE_PACKAGE", raising=False)
    else:
        monkeypatch.setenv("AI_SERVE_PACKAGE", value)
    return TestClient(app, client=("127.0.0.1", 50000)).get("/api/version").json()


def test_the_mac_app_says_so(monkeypatch):
    assert _version(monkeypatch, "mac-app")["package"] == "mac-app"


def test_without_it_the_package_is_empty_and_odd_values_are_dropped(monkeypatch):
    assert _version(monkeypatch, None)["package"] == ""
    assert _version(monkeypatch, "<script>")["package"] == ""
