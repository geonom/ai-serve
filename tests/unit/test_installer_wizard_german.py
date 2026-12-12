"""Every text the setup page shows for an offer has its German (installer/wizard_page/wizard.js: DE, DE_PATTERNS).
Owner 2026-12-08: the faces offer stood in English on the German page -- it came after the translations."""
import itertools
import re
from pathlib import Path

from installer import offers as O

JS = (Path(__file__).resolve().parents[2] / "installer/wizard_page/wizard.js").read_text(encoding="utf-8")


def _de():
    block = JS[JS.index("const DE = {"):JS.index("};", JS.index("const DE = {"))]
    keys = set()
    for m in re.finditer(r"^\s*(?:'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"|(\w+))\s*:", block, re.M):
        keys.add((m.group(1) or m.group(2) or m.group(3) or "").replace("\\'", "'"))
    pats = [re.compile(p) for p in re.findall(r"^\s*\[/(.*?)/,", JS[JS.index("const DE_PATTERNS"):], re.M)]
    return keys, pats


def _machines():
    for system, machine, nvidia in (("Linux", "x86_64", True), ("Linux", "x86_64", False), ("Darwin", "arm64", False),
                                    ("Darwin", "x86_64", False), ("Linux", "aarch64", False)):
        gpus = [(), (4096,), (8192,), (12288,), (16384,), (24576,)] if nvidia else [()]
        for g, ram, disk in itertools.product(gpus, (0, 8192, 16384, 24576, 65536), (0, 15, 40, 500)):
            yield O.Machine(system, machine, nvidia, g, ram, disk)


def test_every_offer_text_has_its_german():
    keys, pats = _de()
    missing = set()
    for m in _machines():
        texts = []
        for o in O.offers(m):
            texts += [o.label, o.what]
            if "(" in o.license:                        # words in a licence ("(models)"), not only its names
                texts.append(o.license)
        texts += [why for _, _, why in O.recommend(m)] + [why for _, _, why in O.cpu_profile(m)]
        for t in texts:
            if t and t not in keys and not any(p.search(t) for p in pats):
                missing.add(t)
    assert not missing, "no German for:\n" + "\n".join(sorted(missing))


def test_every_text_the_page_writes_itself_has_its_german():
    keys, _ = _de()
    used = set(re.findall(r"\btx\('((?:[^'\\]|\\.)*)'", JS)) | set(re.findall(r'\btx\("((?:[^"\\]|\\.)*)"', JS))
    html = (Path(__file__).resolve().parents[2] / "installer/wizard_page/wizard.html").read_text(encoding="utf-8")
    used |= set(re.findall(r'data-t="([^"]+)"', html))
    assert not sorted(t for t in used if t not in keys)
