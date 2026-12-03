#!/usr/bin/env python3
"""Record what the installed plugins really answer (catalog, status, install) into
tests/fixtures/plugins/<plugin>/<date>/<capability>.<endpoint>.json -- the frozen answers the gateway must keep
understanding (docs/contracts/plugins.md, tests/unit/test_plugin_answers_contract.py).

The fixtures are published with the public repo, so they are cleaned first: no models that may only be used
locally (the pattern comes from scripts/make_public.py where it exists), no LoRA names (personal), no paths of this
machine. The access capability (the door: shares, people) is never recorded.
Run with the gateway's plugins running:  PYTHONPATH=. venv/bin/python scripts/record_plugin_answers.py
"""
import asyncio
import datetime
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "tests", "fixtures", "plugins")
try:      # the owner's export rules name the local-only models; a public checkout has none
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from make_public import LOCAL_ONLY
except ImportError:
    LOCAL_ONLY = re.compile(r"(?!x)x")         # matches nothing
PATH = re.compile(r"(/mnt/[^\"\s]*|/home/[^\"\s]*|/Users/[^\"\s]*)")


def clean(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if LOCAL_ONLY.search(str(k)):
                continue
            if k == "loras" and isinstance(v, list):
                out[k] = ["example-lora"] if v else []
                continue
            out[k] = clean(v)
        return out
    if isinstance(obj, list):
        return [clean(v) for v in obj if not (isinstance(v, dict) and LOCAL_ONLY.search(json.dumps(v)[:400]))
                and not (isinstance(v, str) and LOCAL_ONLY.search(v))]
    if isinstance(obj, str):
        return PATH.sub("/opt/ai-serve/plugins/x", obj)
    return obj


async def main():
    from backend.plugins import registry
    from backend.plugins.contracts import CAPABILITIES
    day = datetime.date.today().isoformat()
    for cap in CAPABILITIES:
        if cap == "access":
            continue
        for p in registry.providers(cap):
            for ep in ("catalog", "status", "install"):
                if ep not in p.provision.endpoints:
                    continue
                try:
                    r = await registry.call(p, ep, timeout=20)
                    r.raise_for_status()
                    data = clean(r.json())
                except Exception as e:
                    print(f"skipped {p.id} {cap}.{ep}: {type(e).__name__}")
                    continue
                d = os.path.join(OUT, p.id, day)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{cap}.{ep}.json"), "w") as f:
                    json.dump(data, f, indent=1, sort_keys=True)
                    f.write("\n")
                print(f"recorded {p.id} {cap}.{ep}")


if __name__ == "__main__":
    asyncio.run(main())
