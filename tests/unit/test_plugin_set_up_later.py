"""Setting up a plugin folder that is here already (owner 2026-12-09: confirming later was missing -- a declined or
unconfirmed clone could only be deleted and added again, and {"id"} answered "installed already"). Over HTTP: the
list shows such folders (also ones added by URL), and {"id"} / {"folder"} start a job that waits for the yes
without cloning."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.plugins import install_jobs as J
from backend.plugins import registry
from backend.services.domain import MANIFEST_NAME, ServiceManifest
from installer import plugins as P

client = TestClient(app, client=("127.0.0.1", 50000))
HOST = {"host": "localhost:8030"}


def folder(plugins: Path, name: str, manifest_id: str) -> Path:
    d = plugins / name
    d.mkdir(parents=True)
    (d / "run.sh").write_text("#!/bin/sh\n")
    (d / "run.sh").chmod(0o755)
    (d / MANIFEST_NAME).write_text(json.dumps({
        "id": manifest_id, "name": manifest_id.title(), "command": ["./run.sh"], "port": 8077, "match": [manifest_id],
        "ui": False, "identity": "none", "provides": {"tts": {"catalog": "/v1/engines", "generate": "/v1/generate"}}}))
    P.mark_not_set_up(d)
    return d


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    root = tmp_path / "plugins"
    monkeypatch.setattr(config, "PLUGINS_DIR", str(root))
    monkeypatch.setattr(config, "PLUGIN_SOURCES_FILE", str(tmp_path / "none.json"))
    monkeypatch.setattr(J, "clone", lambda url, dest: pytest.fail("cloned again"))
    J.JOBS.clear()
    made = []

    def manifests():
        return [ServiceManifest.from_dict(json.loads((d / MANIFEST_NAME).read_text()), d) for d in made]
    monkeypatch.setattr(registry, "_manifests", manifests)
    yield root, made
    J.JOBS.clear()


def test_a_folder_added_by_url_and_not_confirmed_is_listed_with_its_folder(plugins):
    root, made = plugins
    made.append(folder(root, "kokoro-plugin", "kokoro"))
    rows = client.get("/api/plugins/available", headers=HOST).json()["plugins"]
    row = next(r for r in rows if r.get("folder") == "kokoro-plugin")
    assert row["state"] == "not_set_up" and row["name"] == "Kokoro" and row["capabilities"] == ["tts"]


def test_by_folder_it_waits_for_the_yes_without_cloning(plugins):
    root, made = plugins
    made.append(folder(root, "kokoro-plugin", "kokoro"))
    r = client.post("/api/plugins/add", json={"folder": "kokoro-plugin"}, headers=HOST)
    assert r.status_code == 202 and r.json()["mode"] == "resume" and r.json()["folder"] == "kokoro-plugin"


def test_by_id_of_a_listed_plugin_not_set_up(plugins):
    root, made = plugins
    made.append(folder(root, "ai-serve-piper", "piper"))       # the official list's Piper, cloned, not confirmed
    r = client.post("/api/plugins/add", json={"id": "ai-serve-piper"}, headers=HOST)
    assert r.status_code == 202, r.text
    assert r.json()["mode"] == "resume" and r.json()["folder"] == "ai-serve-piper"


def test_a_folder_that_isnt_waiting_is_404(plugins):
    root, made = plugins
    d = folder(root, "kokoro-plugin", "kokoro")
    P.mark_set_up(d)
    made.append(d)
    assert client.post("/api/plugins/add", json={"folder": "kokoro-plugin"}, headers=HOST).status_code == 404
    assert client.post("/api/plugins/add", json={"folder": "../etc"}, headers=HOST).status_code == 404
