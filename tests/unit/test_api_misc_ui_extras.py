"""The dashboard asks which extra scripts this installation has (GET /api/ui/extras); the release has none."""
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import dashboard


def test_extras_listed(monkeypatch):
    monkeypatch.setattr(dashboard, "UI_EXTRAS", ["extra/one.js"])
    r = TestClient(app, client=("127.0.0.1", 50000)).get("/api/ui/extras")
    assert r.status_code == 200 and r.json() == {"scripts": ["extra/one.js"]}
