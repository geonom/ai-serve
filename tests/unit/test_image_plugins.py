"""image plugins (backend/plugins/images.py): image backends outside the gateway -- Iris in sd-serve, MOSS in its own
ComfyUI, later the main ComfyUI -- list their models, and /v1/images/* goes to the plugin that lists the model.
Since 2026-10-21 every image model comes from a plugin (ComfyUI is image-serve). The plugin is faked at the
HTTP level and reached only through the plugin registry."""
import base64
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.plugins import images as image_plugins
from backend.plugins import registry
from backend.plugins.contracts import parse_provides
from backend.services.domain import ServiceManifest, ServiceRegistry

client = TestClient(app, client=("127.0.0.1", 50000))
PORT = 8066
PNG = base64.b64encode(b"\x89PNG fake").decode()


class FakeImageServer:
    def __init__(self):
        self.calls = []

    async def ensure_running(self, p, timeout_s=40.0):
        return True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert (request.url.host, request.url.port) == ("127.0.0.1", PORT)
        path = request.url.path
        ctype = request.headers.get("content-type", "")
        body = json.loads(request.content) if request.content and ctype.startswith("application/json") else request.content
        self.calls.append((request.method, path, body, request.headers.get("x-request-id")))
        if path == "/v1/images/models":
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": "iris-turbo", "label": "Iris-3B Turbo (Plugin)", "available": True, "tasks": ["generate"],
                 "aspect_ratios": ["1:1", "16:9"], "steps": {"default": 4, "adjustable": False, "max": 4},
                 "license": "Apache-2.0", "commercial_use": True, "aliases": ["iris"]},
                {"id": "pix-edit", "label": "Pix Edit", "available": True, "tasks": ["edit"], "loras": True},
                {"id": "lora-gen", "label": "Lora Gen", "available": True, "tasks": ["generate"], "loras": True},
                {"id": "group-edit", "label": "Group Edit", "available": True, "tasks": ["edit"], "max_images": 5,
                 "aspect_ratios": ["1:1", "16:9"]},
                {"id": "cutter", "label": "Cutter", "available": True, "tasks": ["remove_background"],
                 "default": True},
                {"id": "enlarger", "label": "Enlarger", "available": True, "tasks": ["upscale"], "default": True}]})
        if path == "/v1/images/generations":
            if body.get("prompt") == "boom":
                return httpx.Response(400, json={"detail": "steps can't be set for this model"})
            return httpx.Response(200, json={"created": 1, "data": [{"b64_json": PNG}]})
        if path == "/v1/images/edits":
            return httpx.Response(200, json={"created": 1, "data": [{"b64_json": PNG}]})
        if path == "/v1/images/loras":
            rows = [{"name": "a/pen.safetensors", "base_model": "lora-gen", "models": ["lora-gen"]},
                    {"name": "edit/light.safetensors", "models": ["pix-edit"]}]
            model = request.url.params.get("model")
            return httpx.Response(200, json={"object": "list",
                                             "data": [r for r in rows if not model or model in r["models"]]})
        if path == "/v1/images/cancel":
            return httpx.Response(200, json={"cancelled": True})
        if path == "/status":
            return httpx.Response(200, json={"busy": False, "workers": []})
        return httpx.Response(404, json={"detail": path})


@pytest.fixture(autouse=True)
def server(monkeypatch):
    from backend.routers import services as svc
    fake = FakeImageServer()
    m = ServiceManifest(id="sd-serve", name="Iris (sd-serve)", description="d", project_dir=Path("/x"),
                        command=("./run.sh",), env={}, port=PORT, bind="127.0.0.1", match=("sd_plugin",),
                        identity="none", ui=False, provides=parse_provides({"image": {
                            "catalog": "/v1/images/models", "generate": "/v1/images/generations",
                            "edit": "/v1/images/edits", "cancel": "/v1/images/cancel", "loras": "/v1/images/loras",
                            "status": "/status", "release": "/release", "gpu": "shared"}}))
    monkeypatch.setattr(svc, "_registry", lambda: ServiceRegistry([m], [], {}))
    monkeypatch.setattr(registry, "_transport", httpx.MockTransport(fake))
    monkeypatch.setattr(registry, "ensure_running", fake.ensure_running)
    monkeypatch.setattr(image_plugins, "_cache", (0.0, [], []))
    return fake


def test_models_come_from_the_plugins():
    rows = {r["id"]: r for r in client.get("/v1/images/models").json()["data"]}
    assert rows["iris-turbo"]["label"] == "Iris-3B Turbo (Plugin)" and rows["iris-turbo"]["provider"] == "sd-serve"
    assert rows["iris-turbo"]["license"] == "Apache-2.0"
    assert "pix-edit" not in rows                                           # edit-only: not in the generate list
    assert "pix-edit" in {r["id"] for r in client.get("/v1/images/models?task=edit").json()["data"]}
    assert "z-image-turbo" not in rows                                      # nothing built in any more


@pytest.mark.parametrize("name", ["iris-turbo", "IRIS"])
def test_generation_goes_to_the_plugin_with_the_request_id(server, name):
    r = client.post("/v1/images/generations", json={"model": name, "prompt": "a fox", "aspect_ratio": "16:9"},
                    headers={"X-Request-Id": "req-0123456789abcdef"})
    assert r.status_code == 200, r.text
    assert r.json()["data"][0]["b64_json"] == PNG
    method, path, body, rid = server.calls[-1]
    assert (method, path, body["model"], body["prompt"], body["aspect_ratio"], rid) == \
           ("POST", "/v1/images/generations", "iris-turbo", "a fox", "16:9", "req-0123456789abcdef")
    assert "size" not in body and "response_format" not in body     # only what the caller sent (found live)


def test_medium_and_brief_reach_the_plugin(server):
    """MOSS's prompt enhancer (image-serve): apps send a medium + brief instead of a layout."""
    brief = {"texts": ["Buch 1"], "scene": "ash field", "must_not": ["people"]}
    r = client.post("/v1/images/generations", json={"prompt": "", "model": "iris-turbo", "medium": "cover",
                                                    "brief": brief})
    assert r.status_code == 200, r.text
    _, _, body, _ = server.calls[-1]
    assert body["medium"] == "cover" and body["brief"] == brief


def test_plugin_refusals_keep_their_status_and_message():
    r = client.post("/v1/images/generations", json={"model": "iris-turbo", "prompt": "boom"})
    assert r.status_code == 400 and "steps" in r.json()["detail"]


def test_an_edit_model_can_not_generate():
    r = client.post("/v1/images/generations", json={"model": "pix-edit", "prompt": "x"})
    assert r.status_code == 400


def test_edit_goes_to_the_plugin_as_multipart(server):
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG", "image/png")},
                    data={"prompt": "make it blue", "model": "pix-edit", "seed": "7"})
    assert r.status_code == 200, r.text
    method, path, body, _ = server.calls[-1]
    assert (method, path) == ("POST", "/v1/images/edits")
    assert b"make it blue" in body and b"pix-edit" in body and b"\x89PNG" in body


def test_edits_take_several_images_in_order_and_an_aspect_ratio(server):
    """A background + up to four figures (owner 2026-10-24): `image` repeated or OpenAI's `image[]`, forwarded as
    repeated `image` parts in the caller's order; `aspect_ratio` = the output's shape."""
    row = next(r for r in client.get("/v1/images/models?task=edit").json()["data"] if r["id"] == "group-edit")
    assert row["max_images"] == 5
    for field in ("image", "image[]"):
        files = [(field, (f"{i}.png", f"\x89PNG-{i}".encode(), "image/png")) for i in range(5)]
        r = client.post("/v1/images/edits", files=files,
                        data={"prompt": "the four from picture 2 in picture 1", "model": "group-edit",
                              "aspect_ratio": "16:9"})
        assert r.status_code == 200, r.text
        _, _, body, _ = server.calls[-1]
        assert body.count(b'name="image"') == 5 and b"image[]" not in body
        assert [body.index(f"\x89PNG-{i}".encode()) for i in range(5)] == sorted(body.index(f"\x89PNG-{i}".encode()) for i in range(5))
        assert b'name="aspect_ratio"' in body and b"16:9" in body


def test_too_many_images_or_a_wrong_shape_are_refused_before_the_plugin(server):
    def edits():
        return [c for c in server.calls if c[1] == "/v1/images/edits"]
    before = len(edits())
    two = [("image", ("1.png", b"\x89PNG")), ("image", ("2.png", b"\x89PNG"))]
    r = client.post("/v1/images/edits", files=two, data={"prompt": "p", "model": "pix-edit"})
    assert r.status_code == 400 and "1" in r.json()["detail"]      # no max_images = one image
    six = [("image", (f"{i}.png", b"\x89PNG")) for i in range(6)]
    r = client.post("/v1/images/edits", files=six, data={"prompt": "p", "model": "group-edit"})
    assert r.status_code == 400 and "5" in r.json()["detail"]
    r = client.post("/v1/images/edits", files=two, data={"prompt": "p", "model": "group-edit", "aspect_ratio": "4:3"})
    assert r.status_code == 400 and "16:9" in r.json()["detail"]
    both = [("image", ("1.png", b"\x89PNG")), ("image[]", ("2.png", b"\x89PNG"))]
    assert client.post("/v1/images/edits", files=both, data={"prompt": "p", "model": "group-edit"}).status_code == 400
    assert client.post("/v1/images/edits", data={"prompt": "p", "model": "group-edit"}).status_code == 400
    assert len(edits()) == before


def test_remove_background_needs_no_prompt_and_goes_to_its_model(server):
    rows = client.get("/v1/images/models?task=remove_background").json()
    assert [r["id"] for r in rows["data"]] == ["cutter"] and rows["default"] == "cutter"
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG", "image/png")},
                    data={"task": "remove_background"})
    assert r.status_code == 200, r.text
    method, path, body, _ = server.calls[-1]
    assert (method, path) == ("POST", "/v1/images/edits")
    assert b"remove_background" in body and b"cutter" in body and b'name="prompt"' not in body


def test_remove_background_refuses_a_model_that_cannot():
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG")},
                    data={"task": "remove_background", "model": "pix-edit"})
    assert r.status_code == 400 and "remove_background" in r.json()["detail"]


def test_upscale_needs_no_prompt_and_forwards_the_scale(server):
    """2026-11-24 (Novel-App: zoomed-in backgrounds): task=upscale on /v1/images/edits, and /v1/images/upscale for
    callers holding base64 -- both reach the upscale model with `scale`."""
    rows = client.get("/v1/images/models?task=upscale").json()
    assert [r["id"] for r in rows["data"]] == ["enlarger"] and rows["default"] == "enlarger"
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG", "image/png")},
                    data={"task": "upscale", "scale": "4"})
    assert r.status_code == 200 and r.json()["model"] == "enlarger"
    body = server.calls[-1][2]
    assert b'name="task"\r\n\r\nupscale' in body and b'name="scale"\r\n\r\n4' in body and b'name="prompt"' not in body
    r = client.post("/v1/images/upscale", json={"image": "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode()})
    assert r.status_code == 200, r.text
    body = server.calls[-1][2]
    assert b'name="scale"\r\n\r\n2' in body and b"\x89PNG" in body and b"enlarger" in body


def test_upscale_refusals(server):
    before = len(server.calls)
    png = {"image": ("a.png", b"\x89PNG", "image/png")}
    assert client.post("/v1/images/edits", files=png, data={"task": "upscale", "scale": "3"}).status_code == 400
    assert client.post("/v1/images/edits", files=png, data={"task": "edit", "prompt": "p", "model": "pix-edit",
                                                            "scale": "2"}).status_code == 400
    assert client.post("/v1/images/upscale", json={"image": "!!", "scale": 2}).status_code == 400
    assert client.post("/v1/images/upscale", json={"image": "QUJD", "scale": 3}).status_code == 422
    r = client.post("/v1/images/upscale", json={"image": "QUJD", "model": "pix-edit"})
    assert r.status_code == 400 and "upscale" in r.json()["detail"]
    assert not [c for c in server.calls[before:] if c[1] == "/v1/images/edits"]


def test_edit_and_style_still_need_a_prompt():
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG")}, data={"model": "pix-edit"})
    assert r.status_code == 400 and "prompt" in r.json()["detail"]


def test_cancel_reaches_the_plugins(server):
    r = client.post("/v1/images/cancel", json={"request_id": "req-0123456789abcdef"})
    assert r.status_code == 200 and r.json()["cancelled"] is True
    assert ("POST", "/v1/images/cancel", {"request_id": "req-0123456789abcdef"}, None) in server.calls


def test_the_answer_says_which_model_made_the_picture():
    """2026-10-30 (Novel-App): an answer must name its model -- also when an unknown name got the default."""
    r = client.post("/v1/images/generations", json={"model": "iris-turbo", "prompt": "a fox"})
    assert r.status_code == 200 and r.json()["model"] == "iris-turbo"
    r = client.post("/v1/images/generations", json={"model": "dall-e-3", "prompt": "a fox"})
    assert r.status_code == 200 and r.json()["model"] == "iris-turbo"          # the default, and it says so


def test_an_unknown_model_is_not_replaced_while_a_plugin_is_missing(monkeypatch):
    """2026-10-30 (Novel-App): during an image plugin's restart a model it lists must not silently become the
    default -- with a plugin not answering, an unknown name is a 503 (retry), not someone else's picture."""
    async def partial(fresh=False):
        entries, _ = await real(fresh=True)
        return entries, ["comfyui: not reachable"]
    real = image_plugins.catalog
    monkeypatch.setattr(image_plugins, "catalog", partial)
    r = client.post("/v1/images/generations", json={"model": "moss-turbo-4-bf16", "prompt": "a sign"})
    assert r.status_code == 503 and "moss-turbo-4-bf16" in r.text
    assert client.post("/v1/images/generations", json={"model": "iris-turbo", "prompt": "a fox"}).status_code == 200


def test_an_unknown_model_name_is_refused_not_replaced():
    """2026-10-30 (Novel-App): with image-serve's manifest refused, z-image-turbo and moss-* silently became Iris.
    Only OpenAI's own names (and "default") mean the default model now."""
    r = client.post("/v1/images/generations", json={"model": "z-image-turbo", "prompt": "a fox"})
    assert r.status_code == 400 and "iris-turbo" in r.text                       # says what exists
    for name in ("dall-e-3", "gpt-image-1", "default", "DALL-E-3"):
        r = client.post("/v1/images/generations", json={"model": name, "prompt": "a fox"})
        assert r.status_code == 200 and r.json()["model"] == "iris-turbo", name
    assert client.post("/v1/images/generations", json={"prompt": "a fox"}).json()["model"] == "iris-turbo"


# --- LoRAs (2026-12-11, owner: the assistant still used /api/comfyui for pictures because /v1/images knew none) -----

def test_rows_say_whether_a_model_takes_loras():
    rows = {r["id"]: r for r in client.get("/v1/images/models?task=all").json()["data"]}
    assert rows["lora-gen"]["loras"] is True and rows["iris-turbo"]["loras"] is False


def test_lora_listing_comes_from_the_plugins(server):
    rows = client.get("/v1/images/loras").json()["data"]
    assert [(r["name"], r["provider"]) for r in rows] == [("a/pen.safetensors", "sd-serve"),
                                                          ("edit/light.safetensors", "sd-serve")]
    rows = client.get("/v1/images/loras?model=LORA-GEN").json()["data"]
    assert [r["name"] for r in rows] == ["a/pen.safetensors"]
    assert server.calls[-1][1] == "/v1/images/loras"
    assert client.get("/v1/images/loras?model=nope").status_code == 400
    assert client.get("/v1/images/loras?model=iris-turbo").json()["data"] == []   # takes none: plugin not asked


def test_generation_forwards_loras(server):
    lo = [{"name": "a/pen.safetensors", "strength": 0.6}]
    r = client.post("/v1/images/generations", json={"model": "lora-gen", "prompt": "x", "loras": lo})
    assert r.status_code == 200, r.text
    assert server.calls[-1][2]["loras"] == [{"name": "a/pen.safetensors", "strength": 0.6}]


@pytest.mark.parametrize("loras", [[{"name": "a"}] * 5, [{"name": "a", "strength": 9}], [{"strength": 1}], "a"])
def test_generation_refuses_bad_loras_before_the_plugin(server, loras):
    n = len(server.calls)
    r = client.post("/v1/images/generations", json={"model": "lora-gen", "prompt": "x", "loras": loras})
    assert r.status_code in (400, 422)
    assert not [c for c in server.calls[n:] if c[1] == "/v1/images/generations"]


def test_a_model_without_loras_refuses_them_before_the_plugin(server):
    n = len(server.calls)
    r = client.post("/v1/images/generations", json={"model": "iris-turbo", "prompt": "x",
                                                    "loras": [{"name": "a/pen.safetensors"}]})
    assert r.status_code == 400 and "LoRA" in r.json()["detail"]
    assert not [c for c in server.calls[n:] if c[1] == "/v1/images/generations"]


def test_edit_forwards_loras_as_json(server):
    lo = json.dumps([{"name": "edit/light.safetensors", "strength": 0.5}])
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG", "image/png")},
                    data={"prompt": "p", "model": "pix-edit", "loras": lo})
    assert r.status_code == 200, r.text
    body = server.calls[-1][2]
    assert b'name="loras"' in body and b"edit/light.safetensors" in body


@pytest.mark.parametrize("model,loras", [("pix-edit", "not json"), ("pix-edit", '{"name": "x"}'),
                                         ("group-edit", '[{"name": "x"}]'), ("cutter", '[{"name": "x"}]')])
def test_edit_refuses_bad_loras_before_the_plugin(server, model, loras):
    n = len(server.calls)
    data = {"model": model, "loras": loras, **({} if model == "cutter" else {"prompt": "p"})}
    if model == "cutter":
        data["task"] = "remove_background"
    r = client.post("/v1/images/edits", files={"image": ("a.png", b"\x89PNG", "image/png")}, data=data)
    assert r.status_code == 400
    assert not [c for c in server.calls[n:] if c[1] == "/v1/images/edits"]
