"""Contract gateway <-> plugins (docs/contracts/plugins.md): what the real plugins answered, frozen in
tests/fixtures/plugins/<plugin>/<date>/<capability>.<endpoint>.json (scripts/record_plugin_answers.py), must stay
fully understood by today's gateway rules (backend/plugins/contracts.py).

Owner 2026-12-03: APIs must not break. Plugins live in their own repos and are updated on their own -- a new gateway
must keep reading every answer a released plugin gives: no catalog entry dropped, no install item lost, a status
that says ready/busy kept as it was. And the plugins' real manifests must stay valid."""
import glob
import json
import os

import pytest

from backend.plugins.contracts import CAPABILITIES, normalize_catalog, normalize_install, normalize_status

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURES = sorted(glob.glob(os.path.join(ROOT, "tests", "fixtures", "plugins", "*", "*", "*.json")))


def _cases(endpoint):
    out = []
    for f in FIXTURES:
        cap, ep = os.path.basename(f)[:-5].split(".")
        if ep == endpoint:
            plugin = f.split(os.sep)[-3]
            out.append(pytest.param(plugin, cap, f, id=f"{plugin}-{f.split(os.sep)[-2]}-{cap}"))
    return out


def _load(f):
    with open(f) as fh:
        return json.load(fh)


def test_there_are_frozen_answers():
    plugins = {f.split(os.sep)[-3] for f in FIXTURES}
    assert {"comfyui", "tts-serve", "stt-serve", "vision-serve", "sd-serve", "piper"} <= plugins


@pytest.mark.parametrize("plugin,cap,f", _cases("catalog"))
def test_every_catalog_entry_is_kept(plugin, cap, f):
    raw = _load(f)
    items = raw[CAPABILITIES[cap]["list"]]
    entries, errors = normalize_catalog(cap, plugin, raw)
    assert not errors, errors
    assert [e["id"] for e in entries] == [i["id"] for i in items]
    for e, i in zip(entries, items):
        assert e["plugin"] == plugin
        for key in ("tasks", "languages", "aspect_ratios", "resolutions", "max_images"):
            if key in i and i[key] not in (None, [], ""):
                assert e.get(key) not in (None, []), f"{i['id']}: {key} lost"


@pytest.mark.parametrize("plugin,cap,f", _cases("status"))
def test_status_is_read_as_it_was(plugin, cap, f):
    raw = _load(f)
    st = normalize_status(raw)
    assert st["busy"] is (raw.get("busy") is True) and st["ready"] is (raw.get("ready") is not False)
    assert len(st["workers"]) == len(raw.get("workers") or [])


@pytest.mark.parametrize("plugin,cap,f", _cases("install"))
def test_every_install_item_is_kept(plugin, cap, f):
    raw = _load(f)
    items, errors = normalize_install(raw)
    assert not errors, errors
    assert [i["id"] for i in items] == [i["id"] for i in raw["items"]]
    assert all(i["state"] == r["state"] for i, r in zip(items, raw["items"]))


# --- the plugins' manifests (llama-serve.service.json), frozen in tests/fixtures/manifests/<app>.<date>.json ------

MANIFESTS = sorted(glob.glob(os.path.join(ROOT, "tests", "fixtures", "manifests", "*.json")))


@pytest.mark.parametrize("f", MANIFESTS, ids=lambda f: os.path.basename(f)[:-5])
def test_a_released_manifest_stays_valid(f, tmp_path):
    """Every field a released app's manifest uses keeps being accepted, and its capabilities and endpoints are read
    the same -- a gateway that refused it would drop the plugin (docs/plugins.md: a refused manifest drops it)."""
    from backend.services.domain import ServiceManifest
    raw = _load(f)
    for rel in [raw["command"][0], raw.get("screenshot")]:          # the files a manifest points at, as stubs
        if isinstance(rel, str) and rel.startswith("./"):
            p = tmp_path / rel[2:]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"#!/bin/sh\n")
            p.chmod(0o755)
    m = ServiceManifest.from_dict(raw, tmp_path)
    assert m.id == raw["id"] and m.port == raw["port"]
    for cap, decl in (raw.get("provides") or {}).items():
        prov = m.provides[cap]
        # every declared endpoint at the path it was declared with, and the GPU mode as declared
        assert prov.endpoints == {k: v for k, v in decl.items() if k != "gpu"}, cap
        assert prov.gpu == decl.get("gpu", "none"), cap
