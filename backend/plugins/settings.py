"""Plugin settings: one format for every plugin, shown in the dashboard (owner 2026-12-11). Pure rules, no I/O.
Tests: tests/unit/test_plugin_settings.py. The contract: docs/contracts/plugins.md, "Settings".

A plugin names its settings address in its status answer (`"settings": "/plugin/settings"` -- in the status answer
and not in the manifest, so older gateways, which refuse unknown manifest fields, simply ignore it). GET there answers
the fields; PUT {"values": {...}} changes them and answers the fields again, or 400 {"errors": {key: text}}.

Threat model: the plugin's answer is untrusted (a bug, or a plugin someone else wrote) -- every field is checked and
cut, broken ones are dropped, a secret's value never comes back (only whether one is set). What the owner sends is
checked against the plugin's own fields before it reaches the plugin: unknown keys, wrong types, values outside the
choices or limits are refused, naming the field. The plugin still checks every value itself (e.g. which folders may
be opened); this layer only makes sure nothing it didn't ask for reaches it. Changing settings is an owner action
(owner at home, Origin of the dashboard itself -- backend/access/policy.py OWNER_ACTIONS).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from backend.plugins.contracts import settings_path  # noqa: F401 -- the address check lives with the status rules

TYPES = ("bool", "choice", "text", "secret", "number", "list")
MAX_FIELDS = 40
MAX_OPTIONS = 50
MAX_LIST = 50
MAX_TEXT = 2000
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_LANG = re.compile(r"^[a-z]{2}$")


class SettingsRefused(ValueError):
    def __init__(self, errors: Dict[str, str]):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def _text(v: Any, limit: int) -> str:
    return " ".join(v.split())[:limit] if isinstance(v, str) else ""


def _labels(v: Any, limit: int) -> Dict[str, str]:
    if not isinstance(v, dict):
        return {}
    return {k: _text(t, limit) for k, t in list(v.items())[:10] if isinstance(k, str) and _LANG.match(k) and _text(t, limit)}


def _number(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return v


def _field(f: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(f, dict) or not isinstance(f.get("key"), str) or not _KEY.match(f["key"]):
        return None
    kind = f.get("type")
    label = _text(f.get("label"), 120)
    if kind not in TYPES or not label:
        return None
    out: Dict[str, Any] = {"key": f["key"], "type": kind, "label": label, "labels": _labels(f.get("labels"), 120),
                           "help": _text(f.get("help"), 400), "helps": _labels(f.get("helps"), 400)}
    v = f.get("value")
    if kind == "bool":
        out["value"] = v is True
    elif kind == "choice":
        opts = []
        for o in f.get("options") if isinstance(f.get("options"), list) else []:
            if isinstance(o, dict) and isinstance(o.get("value"), str) and 0 < len(o["value"]) <= 100:
                opts.append({"value": o["value"], "label": _text(o.get("label"), 120) or o["value"],
                             "labels": _labels(o.get("labels"), 120)})
        if not opts:
            return None
        out["options"] = opts[:MAX_OPTIONS]
        out["value"] = v if any(o["value"] == v for o in out["options"]) else None
    elif kind == "text":
        n = f.get("max_length")
        out["max_length"] = n if type(n) is int and 1 <= n <= MAX_TEXT else MAX_TEXT
        out["value"] = v[:out["max_length"]] if isinstance(v, str) else ""
        out["placeholder"] = _text(f.get("placeholder"), 200)
    elif kind == "secret":
        out["value"] = {"set": bool(v.get("set") is True if isinstance(v, dict) else v)}
    elif kind == "number":
        lo, hi = _number(f.get("min")), _number(f.get("max"))
        out.update(min=lo, max=hi, integer=f.get("integer") is True)
        out["value"] = _number(v)
    elif kind == "list":
        out["value"] = [x[:MAX_TEXT] for x in v if isinstance(x, str)][:MAX_LIST] if isinstance(v, list) else []
        out["placeholder"] = _text(f.get("placeholder"), 200)
    return out


def normalize(raw: Any) -> Dict[str, Any]:
    """A plugin's settings answer -> checked fields (broken ones dropped, a key only once, secrets without value)."""
    if not isinstance(raw, dict):
        return {"fields": [], "note": ""}
    fields, seen = [], set()
    for f in raw.get("fields") if isinstance(raw.get("fields"), list) else []:
        checked = _field(f)
        if checked and checked["key"] not in seen:
            seen.add(checked["key"])
            fields.append(checked)
        if len(fields) >= MAX_FIELDS:
            break
    return {"fields": fields, "note": _text(raw.get("note"), 400)}


def _check(f: Dict[str, Any], v: Any) -> Any:
    kind = f["type"]
    if kind == "bool":
        if not isinstance(v, bool):
            raise ValueError("on or off (true/false)")
        return v
    if kind == "choice":
        if not any(o["value"] == v for o in f["options"]):
            raise ValueError("one of the choices offered")
        return v
    if kind == "text":
        if not isinstance(v, str) or len(v) > f["max_length"]:
            raise ValueError(f"a text of at most {f['max_length']} characters")
        return v
    if kind == "secret":
        if not isinstance(v, str) or len(v) > MAX_TEXT:
            raise ValueError("a text")
        return v
    if kind == "number":
        n = _number(v)
        if n is None or (f["integer"] and not float(n).is_integer()) or (f["min"] is not None and n < f["min"]) \
                or (f["max"] is not None and n > f["max"]):
            raise ValueError("a number" + (f" from {f['min']}" if f["min"] is not None else "")
                             + (f" to {f['max']}" if f["max"] is not None else ""))
        return int(n) if f["integer"] else n
    if kind == "list":
        if not isinstance(v, list) or len(v) > MAX_LIST or not all(isinstance(x, str) and len(x) <= MAX_TEXT for x in v):
            raise ValueError(f"a list of at most {MAX_LIST} texts")
        return v
    raise ValueError("unknown kind")


def parse_update(fields: List[Dict[str, Any]], body: Any) -> Dict[str, Any]:
    """The owner's change -> the values to pass on, or SettingsRefused naming each bad field. An empty secret keeps the
    one set before (it is left out)."""
    if not isinstance(body, dict) or not isinstance(body.get("values"), dict):
        raise SettingsRefused({"values": 'expected {"values": {<key>: <value>}}'})
    by_key = {f["key"]: f for f in fields}
    out, errors = {}, {}
    for k, v in body["values"].items():
        f = by_key.get(k)
        if f is None:
            errors[str(k)[:60]] = "this plugin has no such setting"
            continue
        if f["type"] == "secret" and v == "":
            continue
        try:
            out[k] = _check(f, v)
        except ValueError as e:
            errors[k] = str(e)
    if errors:
        raise SettingsRefused(errors)
    return out


def _only_fields(keys: set, errs: Any) -> Dict[str, str]:
    if not isinstance(errs, dict):
        return {}
    return {k: _text(v, 300) for k, v in errs.items() if k in keys and isinstance(v, str) and _text(v, 300)}


def plugin_errors(fields: List[Dict[str, Any]], raw: Any) -> Dict[str, str]:
    """A plugin's 400 answer {"errors": {key: text}} -> only its own fields, texts cut."""
    return _only_fields({f["key"] for f in fields}, raw.get("errors") if isinstance(raw, dict) else None)


def plugin_errors_i18n(fields: List[Dict[str, Any]], raw: Any) -> Dict[str, Dict[str, str]]:
    """The same refusal in other languages, {"errors_i18n": {"de": {key: text}}} -> per language, own fields only."""
    keys = {f["key"] for f in fields}
    tr = raw.get("errors_i18n") if isinstance(raw, dict) else None
    if not isinstance(tr, dict):
        return {}
    out = {}
    for lang, errs in list(tr.items())[:10]:
        if isinstance(lang, str) and _LANG.match(lang):
            checked = _only_fields(keys, errs)
            if checked:
                out[lang] = checked
    return out
