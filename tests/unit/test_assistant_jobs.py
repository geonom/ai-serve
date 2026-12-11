"""The personal assistant for apps (capability `assistant`, backend/routers/assistant_jobs.py, owner 2026-12-10: "ein
Assistent, der über das Gateway genutzt werden kann"): POST /v1/assistant/jobs hands a goal (and files) to the
assistant plugin, GET follows the job, files come only from below the plugin's own job path, cancel stops it. The
plugin is faked at the HTTP level."""
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.plugins import registry
from backend.plugins.contracts import ContractError, parse_provides
from backend.services.domain import ServiceManifest, ServiceRegistry

client = TestClient(app, client=("127.0.0.1", 50000))
PORT = 8098


class FakeAssistant:
    def __init__(self):
        self.created = []
        self.status = "running"

    async def ensure_running(self, p, timeout_s=40.0):
        return True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/jobs" and request.method == "POST":
            self.created.append(json.loads(request.content))
            return httpx.Response(202, json={"id": "job-1", "status": "queued"})
        if path == "/api/v1/jobs/job-1" and request.method == "GET":
            out = {"id": "job-1", "status": self.status, "message": "working: chart.bar", "error": None}
            if self.status == "done":
                out["result"] = {"text": "Here is the chart.", "data": {"steps": [{"tool": "chart.bar"}]},
                                 "files": [{"name": "Sales.png", "type": "image/png",
                                            "url": "/api/v1/jobs/job-1/files/f-1"},
                                           {"name": "evil.png", "type": "image/png", "url": "/admin/secret"}]}
            return httpx.Response(200, json=out)
        if path == "/api/v1/jobs/job-1/cancel":
            return httpx.Response(200, json={"id": "job-1", "status": "cancelled", "message": "", "error": None})
        if path == "/api/v1/jobs/job-1/files/f-1":
            return httpx.Response(200, content=b"PNG", headers={"content-type": "image/png"})
        return httpx.Response(404, json={"detail": path})


def _manifest():
    return ServiceManifest(id="assistant", name="Assistant", description="d", project_dir=Path("/x"),
                           command=("./run.sh",), env={}, port=PORT, bind="127.0.0.1", match=("x",), identity="multi",
                           ui=True, provides=parse_provides({"assistant": {"jobs": "/api/v1/jobs"}}))


@pytest.fixture
def fake(monkeypatch):
    from backend.routers import services as svc
    f = FakeAssistant()
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([_manifest()], [], {}))
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(f))
    monkeypatch.setattr(registry, "ensure_running", f.ensure_running)
    return f


def test_contract_needs_jobs_and_never_a_gpu():
    with pytest.raises(ContractError):
        parse_provides({"assistant": {}})
    with pytest.raises(ContractError):
        parse_provides({"assistant": {"jobs": "/j", "gpu": "shared", "status": "/s", "release": "/r"}})


def test_a_goal_becomes_a_job(fake):
    r = client.post("/v1/assistant/jobs", json={"goal": "Make a chart of the sales", "confirm_plan": True})
    assert r.status_code == 202 and r.json() == {"id": "assistant.job-1", "status": "queued"}
    assert fake.created == [{"goal": "Make a chart of the sales", "confirm_plan": True}]


def test_follow_the_job_and_fetch_its_files(fake):
    r = client.get("/v1/assistant/jobs/assistant.job-1")
    assert r.json()["status"] == "running" and r.json()["message"] == "working: chart.bar"
    fake.status = "done"
    done = client.get("/v1/assistant/jobs/assistant.job-1").json()
    assert done["result"]["text"] == "Here is the chart."
    assert done["result"]["data"]["steps"][0]["tool"] == "chart.bar"
    urls = [f["url"] for f in done["result"]["files"]]
    assert urls[0] == "/v1/assistant/jobs/assistant.job-1/files/Sales.png"
    got = client.get(urls[0])
    assert got.status_code == 200 and got.content == b"PNG" and got.headers["content-type"] == "image/png"
    # a file the plugin claims outside its own job path is never fetched
    assert client.get("/v1/assistant/jobs/assistant.job-1/files/evil.png").status_code == 404


def test_cancel(fake):
    assert client.post("/v1/assistant/jobs/assistant.job-1/cancel").json()["status"] == "cancelled"


@pytest.mark.parametrize("body", [{}, {"goal": ""}, {"goal": 5}, {"goal": "x", "files": "nope"}, [],
                                  {"goal": "x", "confirm_plan": "yes"}])
def test_bad_requests_stay_here(fake, body):
    assert client.post("/v1/assistant/jobs", json=body).status_code == 400
    assert fake.created == []


def test_unknown_refs(fake):
    for ref in ("nope", "other.job-1", "assistant.", "assistant.a/b"):
        assert client.get(f"/v1/assistant/jobs/{ref}").status_code == 404


def test_no_assistant_plugin(monkeypatch):
    from backend.routers import services as svc
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([], [], {}))
    r = client.post("/v1/assistant/jobs", json={"goal": "x"})
    assert r.status_code == 503 and "assistant" in r.json()["detail"]
