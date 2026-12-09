"""`/terminate` stops the gateway. Security review 2026-12-09: as a GET any web page could trigger it with an <img>.
POST only now (a foreign page's POST carries its Origin; and a page's request is marked Sec-Fetch-Site: cross-site
-- both refused by the access policy). os.kill is replaced here, so nothing is stopped."""
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers import dashboard


@pytest.fixture
def kills(monkeypatch):
    seen = []
    monkeypatch.setattr(dashboard.os, "kill", lambda pid, sig: seen.append((pid, sig)))
    return seen


def client():
    return TestClient(app, client=("127.0.0.1", 50000))


def test_terminate_is_a_post_route_only():
    assert [r.methods for r in dashboard.router.routes if r.path == "/terminate"] == [{"POST"}]


def test_a_get_stops_nothing(kills):
    client().get("/terminate", headers={"host": "localhost:8030"})
    assert kills == []


def test_a_post_from_the_dashboard_or_the_cli_stops_it(kills):
    assert client().post("/terminate", headers={"host": "localhost:8030"}).status_code == 200
    assert client().post("/terminate", headers={"host": "localhost:8030", "origin": "http://localhost:8030"}).status_code == 200
    assert len(kills) == 2


def test_a_post_from_another_page_stops_nothing(kills):
    for h in ({"origin": "http://localhost:8188"}, {"origin": "https://evil.example"}, {"sec-fetch-site": "cross-site"}):
        assert client().post("/terminate", headers={"host": "localhost:8030", **h}).status_code == 403
    assert kills == []
