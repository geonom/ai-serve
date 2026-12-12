"""Text recognition from `ocr` plugins (backend/plugins/ocr.py; owner 2026-12-12: a CPU way for machines without a GPU,
first plugin ai-serve-ocr = RapidOCR, ~0.5 s per page). /api/ocr takes it for plain text (modes content and markdown)
when there is no GPU, or when asked (engine "text"); NuExtract stays the way for structured extraction. The plugin is
faked at the HTTP level and reached only through the plugin registry."""
import base64
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.plugins import ocr, registry
from backend.plugins.contracts import ContractError, normalize_catalog, parse_provides
from backend.services.domain import ServiceManifest, ServiceRegistry

client = TestClient(app, client=("127.0.0.1", 50000))
PORT = 8107
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 32).decode()


class TestRules:
    @pytest.mark.parametrize("engine,mode,gpu,plugin,want", [
        (None, "markdown", False, True, "text"),          # no GPU: the fast CPU way for plain text
        (None, "content", False, True, "text"),
        (None, "markdown", True, True, "model"),          # a GPU: NuExtract as before
        (None, "markdown", False, False, "model"),        # no plugin: as before
        (None, "structured", False, True, "model"),       # fields need the model
        ("auto", "content", False, True, "text"),
        ("text", "markdown", True, True, "text"),         # asked for
        ("model", "markdown", False, True, "model"),
    ])
    def test_choose(self, engine, mode, gpu, plugin, want):
        assert ocr.choose(engine, mode, gpu=gpu, plugin=plugin) == want

    @pytest.mark.parametrize("engine,mode,plugin,says", [
        ("text", "structured", True, "plain text"), ("text", "markdown", False, "install"),
        ("bogus", "markdown", True, "auto, text or model")])
    def test_refused(self, engine, mode, plugin, says):
        with pytest.raises(ocr.OcrError, match=says):
            ocr.choose(engine, mode, gpu=False, plugin=plugin)

    def test_contract(self):
        p = parse_provides({"ocr": {"catalog": "/v1/catalog", "recognize": "/v1/recognize"}})["ocr"]
        assert p.gpu == "none"
        with pytest.raises(ContractError):
            parse_provides({"ocr": {"catalog": "/v1/catalog"}})
        rows, errors = normalize_catalog("ocr", "ai-serve-ocr", {"data": [
            {"id": "rapidocr", "label": "RapidOCR", "available": True, "languages": ["de", "en", "x y"]}]})
        assert rows[0]["languages"] == ["de", "en"] and not errors

    def test_answers_are_checked(self):
        assert ocr.normalize_pages({"pages": [{"text": "a\nb", "lines": [{"text": "a"}]}, {"text": ""}]}, 2) == \
            ["a\nb", ""]
        for bad in ({}, {"pages": "x"}, {"pages": [{"text": 3}]}, {"pages": [{"text": "a"}]}):
            with pytest.raises(ocr.OcrError):
                ocr.normalize_pages(bad, 2)


class FakeOcr:
    def __init__(self):
        self.calls = []

    async def ensure_running(self, p, timeout_s=40.0):
        return True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/catalog":
            return httpx.Response(200, json={"data": [{"id": "rapidocr", "label": "RapidOCR", "available": True,
                                                       "languages": ["de", "en"]}]})
        if request.url.path == "/v1/recognize":
            body = json.loads(request.content)
            self.calls.append(body)
            return httpx.Response(200, json={"pages": [{"text": f"Seite {i + 1}: Grüße"}
                                                       for i in range(len(body["images_base64"]))]})
        return httpx.Response(404, json={"detail": request.url.path})


@pytest.fixture
def fake(monkeypatch):
    from backend.routers import services as svc
    f = FakeOcr()
    m = ServiceManifest(id="ai-serve-ocr", name="OCR", description="d", project_dir=Path("/x"), command=("./run.sh",),
                        env={}, port=PORT, bind="127.0.0.1", match=("x",), identity="none", ui=False,
                        provides=parse_provides({"ocr": {"catalog": "/v1/catalog", "recognize": "/v1/recognize"}}))
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([m], [], {}))
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(f))
    monkeypatch.setattr(registry, "ensure_running", f.ensure_running)
    return f


def test_api_ocr_asked_for_text_uses_the_plugin_and_keeps_its_answer_shape(fake):
    r = client.post("/api/ocr", json={"images_base64": [PNG, PNG], "mode": "markdown", "engine": "text"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["status"] == "completed" and j["engine"] == "text" and j["parsed"] is None
    assert j["content"] == "Seite 1: Grüße\n\n<!-- PAGE BREAK -->\n\nSeite 2: Grüße"
    assert [p["content"] for p in j["pages"]] == ["Seite 1: Grüße", "Seite 2: Grüße"]
    assert len(fake.calls) == 1 and len(fake.calls[0]["images_base64"]) == 2


def test_api_ocr_without_a_gpu_takes_the_plugin_by_itself(fake, monkeypatch):
    async def no_gpu():
        return False
    monkeypatch.setattr(ocr, "accelerator", no_gpu)
    j = client.post("/api/ocr", json={"images_base64": [PNG], "mode": "content"}).json()
    assert j["engine"] == "text" and j["content"] == "Seite 1: Grüße"


def test_api_ocr_structured_never_goes_to_text_recognition(fake):
    r = client.post("/api/ocr", json={"images_base64": [PNG], "mode": "structured", "template": "{}",
                                      "engine": "text"})
    assert r.status_code == 400 and "plain text" in r.json()["detail"]
