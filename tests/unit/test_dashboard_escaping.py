"""The dashboard puts names into HTML. Security review 2026-12-09: model file names, paths and a plugin's unload
endpoint went into innerHTML unescaped -- the endpoint even into an onclick attribute (script). Their sources are the
owner's own today (Hugging Face names are restricted), but a plugin answers with whatever it likes. Now: escHtml()
for text and attributes, and no value inside an inline handler. Run with node (the helper) and as a source check."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP = (Path(__file__).resolve().parents[2] / "frontend" / "app.js").read_text(encoding="utf-8")


def _helper() -> str:
    m = re.search(r"^function escHtml\(.*?^}", APP, re.S | re.M)
    assert m, "frontend/app.js has no escHtml()"
    return m.group(0)


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_esc_html_escapes_markup_and_quotes():
    js = _helper() + "\nconsole.log(escHtml(`<img src=x onerror=alert(1)>\"'&`), escHtml(null), escHtml(7));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30).stdout.strip()
    assert out == "&lt;img src=x onerror=alert(1)&gt;&quot;&#39;&amp;  7"


@pytest.mark.parametrize("raw", [
    "${m.path}", "${m.name}", "${inst.model.split('/').pop()}", "'${inst.unload_endpoint}'",
])
def test_no_raw_value_in_the_flagged_templates(raw):
    assert raw not in APP


def test_no_text_value_inside_an_inline_handler():
    """Text goes into a data- attribute the handler reads; only numbers from the gateway (a GPU index, a port) are
    still written into a handler, unquoted."""
    assert not re.search(r"on[a-z]+=\"[^\"]*'\$\{", APP)
