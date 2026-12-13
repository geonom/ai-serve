"""Notices for the person at this machine (owner 2026-12-13): what the menu bar icon on the Mac -- and later a Linux or
Windows counterpart -- may show as a system notification. Pure; I/O in backend/notices.py, tests
tests/unit/test_notice_rules.py.

Three kinds, nothing else (routine like "model loaded" stays in the dashboard's events):
- needs_you: something waits for the person's yes (a tool call, a plugin's setup) -- the reason this exists;
- done: a job the person started has finished (the plugin decides which of its jobs are worth it);
- problem: something broke that only the person can fix -- it pops up only once it happened again (count >= 2).

The owner's settings (notice_settings.json, parse_settings): notices at all, which kinds, which sources (plugins and
ai-serve itself) may pop up. Settings decide what pops up as a system notification; the list in the dashboard still
shows everything that is waiting.

Against floods (owner 2026-12-13: "the person is never swamped"): a source pops up at most once per WINDOW_S[kind];
all sources together at most BUDGET pop-ups per window (3 in 10 minutes, 10 in an hour); what comes in between is
listed but quiet (the menu and the dashboard still show it). A cause that went and came back doesn't pop up again
within its window. A muted source never pops up. Clients add their own guard: several new ones at once become one
notification (Collapse, below; the Mac icon does the same). A plugin gives at most
MAX_PER_PLUGIN notices of TEXT_MAX characters, plain text without links.

Privacy (notifications show on a locked screen): texts name what waits, never its contents -- a tool call's
arguments (recipient, subject) are not in the text. Plugins are asked the same in docs/plugins.md; the length limit
and the stripping of links are what can be checked here."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

KINDS = ("needs_you", "done", "problem")
WINDOW_S = {"needs_you": 60.0, "done": 600.0, "problem": 600.0}
TEXT_MAX = 160
MAX_PER_PLUGIN = 5
MAX_NOTICES = 50
BUDGET = ((600.0, 3), (3600.0, 10))      # (seconds, pop-ups) for all sources together
KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]|\x1b\[[0-9;]*[A-Za-z]")
_LINK = re.compile(r"\b[a-z][a-z0-9+.-]*://\S*", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    """Something that is true right now and may deserve a notice."""
    source: str          # a plugin id, or "ai-serve"
    kind: str
    key: str             # stable while the cause lasts
    text: str
    count: int = 1       # problems: how often it happened
    since: Optional[float] = None   # when it came about (Unix time), if the source knows; else when first seen


def clean_text(raw: Any) -> str:
    """One plain line: no control characters or terminal colours, no links, at most TEXT_MAX characters."""
    if not isinstance(raw, str):
        return ""
    text = _CONTROL.sub(" ", _CONTROL.sub("", raw.replace("\n", " ").replace("\t", " ")))
    text = _LINK.sub("", text)
    text = " ".join(text.split())
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX - 1] + "…"


def from_plugin(plugin_id: str, raw: Any) -> Tuple[List[Candidate], List[str]]:
    """A plugin's `notices` answer -> its candidates (checked) and what was refused."""
    items = raw.get("notices") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], [f"{plugin_id}: notices: {{\"notices\": [ ... ]}} expected"]
    out: List[Candidate] = []
    errors: List[str] = []
    for i, it in enumerate(items):
        where = f"{plugin_id}: notice {i + 1}"
        if len(out) >= MAX_PER_PLUGIN:
            errors.append(f"{plugin_id}: more than {MAX_PER_PLUGIN} notices; the rest left out")
            break
        if not isinstance(it, dict):
            errors.append(f"{where}: an object expected")
            continue
        kind, key, text = it.get("kind"), it.get("key"), clean_text(it.get("text"))
        if kind not in KINDS:
            errors.append(f"{where}: kind must be one of {', '.join(KINDS)}")
            continue
        if not isinstance(key, str) or not KEY_RE.match(key):
            errors.append(f"{where}: key: letters, digits, '.', '_', ':', '-', at most 80")
            continue
        if not text:
            errors.append(f"{where}: text missing")
            continue
        count, since = it.get("count"), it.get("since")
        out.append(Candidate(plugin_id, kind, key, text, count if type(count) is int and count > 0 else 1,
                             float(since) if isinstance(since, (int, float)) and not isinstance(since, bool)
                             and since > 0 else None))
    return out, errors


def from_confirmations(confs: Iterable[Mapping[str, Any]], names: Mapping[str, str]) -> List[Candidate]:
    """Tool calls waiting for the person's yes (backend/plugins/tool_rules.Confirmation.public()); the tool's name and
    plugin only, never its arguments."""
    out = []
    for c in confs:
        if c.get("state") != "pending":
            continue
        plugin = str(c.get("plugin") or "")
        created = c.get("created_at")
        out.append(Candidate(plugin or "ai-serve", "needs_you", f"confirm:{c.get('id')}",
                             clean_text(f"{names.get(plugin) or plugin or 'A plugin'} wants to run "
                                        f"{c.get('tool')} -- it waits for your yes"),
                             since=created if isinstance(created, (int, float)) else None))
    return out


def from_install_jobs(jobs: Iterable[Mapping[str, Any]]) -> List[Candidate]:
    """Plugin installs whose setup waits for the person's yes (backend/plugins/install_jobs.py)."""
    return [Candidate("ai-serve", "needs_you", f"install:{j.get('id')}",
                      clean_text(f"The setup of {j.get('folder')} waits for your yes"),
                      since=j.get("created") if isinstance(j.get("created"), (int, float)) else None)
            for j in jobs if j.get("state") == "awaiting_confirmation"]


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    kinds: Tuple[str, ...] = KINDS
    muted: Tuple[str, ...] = ()           # sources that never pop up

    def allows(self, c: "Candidate") -> bool:
        return self.enabled and c.kind in self.kinds and c.source not in self.muted

    def public(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "kinds": list(self.kinds), "muted": list(self.muted)}


def parse_settings(raw: Any) -> Settings:
    """notice_settings.json / PUT body -> Settings; ValueError naming the first problem. Missing fields = defaults."""
    if raw is None:
        return Settings()
    if not isinstance(raw, dict) or set(raw) - {"enabled", "kinds", "muted"}:
        raise ValueError('expected {"enabled": bool, "kinds": [...], "muted": [...]}')
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("enabled: true or false")
    kinds = raw.get("kinds", list(KINDS))
    if not isinstance(kinds, list) or any(k not in KINDS for k in kinds):
        raise ValueError(f"kinds: a list of {', '.join(KINDS)}")
    muted = raw.get("muted", [])
    if not isinstance(muted, list) or len(muted) > 200 or not all(isinstance(m, str) and KEY_RE.match(m) for m in muted):
        raise ValueError("muted: a list of plugin ids (or ai-serve)")
    return Settings(enabled, tuple(k for k in KINDS if k in kinds), tuple(sorted(set(muted))))


class Board:
    """The notices now, and which of them may pop up. Time comes in from outside (tests pass it)."""

    def __init__(self) -> None:
        self._seq = 0
        self._now: Dict[Tuple[str, str], Dict[str, Any]] = {}     # (source, key) -> notice
        self._source_popped: Dict[Tuple[str, str], float] = {}    # (source, kind) -> when one last popped up
        self._key_popped: Dict[Tuple[str, str], float] = {}       # (source, key) -> when it last popped up
        self._popped: List[float] = []                             # every pop-up's time, for BUDGET

    def _may_pop(self, c: Candidate, now: float, settings: Settings) -> bool:
        if not settings.allows(c):
            return False
        if c.kind == "problem" and c.count < 2:
            return False
        window = WINDOW_S[c.kind]
        if now - self._source_popped.get((c.source, c.kind), -1e18) < window:
            return False
        if now - self._key_popped.get((c.source, c.key), -1e18) < window:
            return False
        for seconds, most in BUDGET:
            if sum(1 for t in self._popped if now - t < seconds) >= most:
                return False
        return True

    def _new(self, c: Candidate, now: float, settings: Settings) -> Dict[str, Any]:
        self._seq += 1
        pop = self._may_pop(c, now, settings)
        if pop:
            self._source_popped[(c.source, c.kind)] = now
            self._key_popped[(c.source, c.key)] = now
            self._popped = [t for t in self._popped if now - t < max(s for s, _ in BUDGET)] + [now]
        return {"id": self._seq, "source": c.source, "kind": c.kind, "key": c.key, "text": c.text,
                "count": c.count, "since": c.since if c.since is not None and c.since <= now else now,
                "notify": pop, "allowed": settings.allows(c)}

    def update(self, candidates: Iterable[Candidate], now: float, settings: Optional[Settings] = None) -> None:
        settings = settings or Settings()
        seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for c in candidates:
            k = (c.source, c.key)
            if k in seen:
                continue
            old = self._now.get(k)
            if old is None or old["kind"] != c.kind:
                seen[k] = self._new(c, now, settings)
            elif c.kind == "problem" and c.count > old["count"] and not old["notify"] and self._may_pop(c, now, settings):
                seen[k] = self._new(c, now, settings)        # it happened again: now worth popping up (new id)
            else:
                seen[k] = {**old, "text": c.text, "count": c.count, "allowed": settings.allows(c)}
        self._now = seen

    def notices(self) -> List[Dict[str, Any]]:
        return sorted((dict(n) for n in self._now.values()), key=lambda n: -n["id"])[:MAX_NOTICES]


def collapse(fresh: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """What a client shows for the notices that are new to it in one look: one notification each when there is one,
    else a single one that says how many (a client never shows a burst). [{"title", "text"}]."""
    if not fresh:
        return []
    if len(fresh) == 1:
        n = fresh[0]
        return [{"title": str(n.get("source_name") or n.get("source") or "ai-serve"), "text": str(n.get("text") or "")}]
    return [{"title": "ai-serve", "text": f"{len(fresh)} new notices -- open ai-serve to see them"}]
