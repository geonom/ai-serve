#!/usr/bin/env python3
"""Write docs/contracts/openapi-v1.json: the /v1 and /public/v1 part of today's OpenAPI schema -- what clients are
promised (docs/contracts/v1.md). Run it after an intended addition; tests/unit/test_api_contract.py refuses breaking
changes against the frozen file and asks for this script when something was added."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FROZEN = os.path.join(ROOT, "docs", "contracts", "openapi-v1.json")


def current():
    from backend.api_contract import freeze
    from backend.main import app
    return freeze(app.openapi())


def main():
    from backend.api_contract import breaking_changes
    new = current()
    if os.path.exists(FROZEN) and "--force" not in sys.argv:
        with open(FROZEN) as f:
            broken = breaking_changes(json.load(f), new)
        if broken:
            sys.exit("Not frozen -- these break clients (a new path or version instead, or --force after asking "
                     "the owner):\n  " + "\n  ".join(broken))
    with open(FROZEN, "w") as f:
        json.dump(new, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{FROZEN}: {sum(len(v) for v in new['paths'].values())} operations frozen")


if __name__ == "__main__":
    main()
