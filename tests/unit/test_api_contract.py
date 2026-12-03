"""The /v1 and /public/v1 contract (docs/contracts/v1.md): today's OpenAPI schema against the frozen one in
docs/contracts/openapi-v1.json (rules backend/api_contract.py). Owner 2026-12-03: APIs must not break.

- Nothing frozen may break: a breaking change needs a new path or version, not an edit.
- What was added must be frozen too (scripts/freeze_api.py), so it becomes a promise -- an addition nobody froze
  would otherwise be free to vanish again."""
import json
import os

from backend.api_contract import breaking_changes, freeze
from backend.main import app

FROZEN = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "contracts", "openapi-v1.json")


def _frozen():
    with open(FROZEN) as f:
        return json.load(f)


def test_nothing_promised_breaks():
    broken = breaking_changes(_frozen(), app.openapi())
    assert not broken, ("These changes break clients of /v1 or /public/v1 -- keep the old form (add a new field, "
                        "path or version instead):\n  " + "\n  ".join(broken))


def test_additions_are_frozen():
    now = json.loads(json.dumps(freeze(app.openapi()), sort_keys=True))
    old = json.loads(json.dumps(_frozen(), sort_keys=True))
    assert now == old, "The /v1 API has additions that aren't promised yet -- run: python scripts/freeze_api.py"
