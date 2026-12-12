"""Prompts kept warm across a model server's restart -- an option, off unless AI_SERVE_PROMPT_STATES=on (owner
2026-12-12). Pure rules; the endpoint is POST /v1/llm/prompt-states (backend/routers/prompt_states.py), the launch
flag `--slot-save-path` is added in backend/model_manager.py. Tests: tests/unit/test_prompt_states.py.

Why: on a machine without a GPU the expensive part of an assistant is reading its fixed system prompts -- Gemma 4 E2B
on a 6-core Ryzen 5 5600X read a job step's 9000 tokens in 50 s. llama.cpp keeps them in RAM while its process lives,
but the gateway stops an idle model after its keep-alive. llama-server can save a slot to disk and load it back
(measured: 0.05 s to save, 80 MB; 0.07 s back after a restart; the next call read 12 new tokens instead of 9000).

Rules:
- A state is only valid for the model file and the llama.cpp build that made it: one folder per (file name, size,
  mtime, server binary, its size and mtime).
- Privacy: an app warms with a system prompt and a placeholder message; the state saved right after must hold exactly
  what that call read (saved_is_ours) -- if another request came in between, the file just written is dropped. So a
  state never holds anyone's conversation.
- Names are an app's own few ("assistant-chat"); one file per name and system prompt (by its sha256), so switching
  between a few prompts (tools switched on and off) stays fast. Each name keeps its last keep() prompts (owner
  2026-12-12: "die letzten fünf unique system prompts"; AI_SERVE_PROMPT_STATES_KEEP, 1..MAX_KEEP): a new one replaces
  the least recently used of that name, only after it was saved. These are derived files, made again by reading the
  prompt. At most MAX_NAMES names per model folder -- past that a new name is refused, no other name's file is deleted
  to make room (the owner deletes the folder when they want).
- On a GPU the gain is small (12B on an RTX 3090 reads 9000 tokens in ~2 s): it matters for CPUs and Macs."""
from __future__ import annotations

import hashlib
import os
import re
from typing import List, NamedTuple

MAX_NAMES = 8
DEFAULT_KEEP = 5
MAX_KEEP = 20
MAX_PLACEHOLDER = 200        # the warming call's user message: a placeholder, never a conversation
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_ON = ("on", "1", "yes", "true")


class StateError(ValueError):
    pass


def enabled() -> bool:
    return os.environ.get("AI_SERVE_PROMPT_STATES", "off").strip().lower() in _ON


def _stamp(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}"


def state_dir(root: str, model_path: str, server_binary: str) -> str:
    """The folder for this model file and this llama.cpp; another file or build gets another folder."""
    key = hashlib.sha256(f"{_stamp(model_path)}||{_stamp(server_binary)}".encode()).hexdigest()[:16]
    return os.path.join(root, f"{os.path.basename(model_path)}-{key}")


def keep() -> int:
    """How many system prompts each name keeps (AI_SERVE_PROMPT_STATES_KEEP)."""
    try:
        n = int(os.environ.get("AI_SERVE_PROMPT_STATES_KEEP", DEFAULT_KEEP))
    except ValueError:
        return DEFAULT_KEEP
    return max(1, min(MAX_KEEP, n))


def check_name(name) -> str:
    if not isinstance(name, str) or not _NAME.match(name):
        raise StateError("name: 1-64 of a-z 0-9 . _ - (starting with a letter or digit)")
    return name


def file_name(name, system: str) -> str:
    """One file per name and system prompt: <name>@<16 hex of the prompt's sha256>.bin ('@' is never in a name)."""
    digest = hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]
    return f"{check_name(name)}@{digest}.bin"


class Plan(NamedTuple):
    action: str                  # "restore" | "save"
    file: str
    drop: List[str]              # after a successful save: this name's least recently used files past keep()


def plan(folder: str, name: str, system: str) -> Plan:
    """Restore when this name saved this prompt before, else save (and what that save replaces); StateError past the
    cap of names."""
    fn = file_name(name, system)
    if os.path.isfile(os.path.join(folder, fn)):
        return Plan("restore", fn, [])
    have = [f for f in os.listdir(folder) if f.endswith(".bin") and "@" in f] if os.path.isdir(folder) else []
    names = {f.split("@", 1)[0] for f in have}
    if name not in names and len(names) >= MAX_NAMES:
        raise StateError(f"at most {MAX_NAMES} names of saved prompts per model -- delete {folder} to start over")
    mine = sorted((f for f in have if f.split("@", 1)[0] == name),
                  key=lambda f: os.path.getmtime(os.path.join(folder, f)))
    over = len(mine) + 1 - keep()
    return Plan("save", fn, mine[:over] if over > 0 else [])


def check_messages(messages):
    """Exactly a system message and one short user placeholder (text only): what is warmed and saved can't be anyone's
    conversation."""
    if (not isinstance(messages, list) or len(messages) != 2 or not all(isinstance(m, dict) for m in messages)
            or messages[0].get("role") != "system" or messages[1].get("role") != "user"
            or not isinstance(messages[0].get("content"), str) or not isinstance(messages[1].get("content"), str)):
        raise StateError("messages: a system message and one short user placeholder, as text")
    if len(messages[1]["content"]) > MAX_PLACEHOLDER:
        raise StateError(f"the user message is a placeholder: at most {MAX_PLACEHOLDER} characters")
    return messages


def saved_is_ours(n_saved: int, prompt_n: int, cache_n: int) -> bool:
    """The slot held exactly what the warming call read (its prompt, maybe its one generated token)."""
    expected = int(prompt_n or 0) + int(cache_n or 0)
    return expected > 0 and n_saved in (expected, expected + 1)
