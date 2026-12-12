"""Prompts kept warm across a model server's restart (backend/prompt_states.py; owner 2026-12-12: "als Option").
Measured with Gemma 4 E2B on a 6-core CPU: a job step's 9000-token system prompt read in 50 s, saved in 0.05 s, back
in 0.07 s after a restart -- the next call read 12 new tokens."""
import os

import pytest

from backend import prompt_states as P


def test_off_unless_switched_on(monkeypatch):
    monkeypatch.delenv("AI_SERVE_PROMPT_STATES", raising=False)
    assert not P.enabled()
    for v in ("on", "1", "yes", "true"):
        monkeypatch.setenv("AI_SERVE_PROMPT_STATES", v)
        assert P.enabled()
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES", "off")
    assert not P.enabled()


def test_a_folder_belongs_to_one_model_file_and_one_llama_cpp(tmp_path):
    model, binary = tmp_path / "m.gguf", tmp_path / "llama-server"
    model.write_bytes(b"x" * 10)
    binary.write_bytes(b"y")
    a = P.state_dir(str(tmp_path / "states"), str(model), str(binary))
    assert a.startswith(str(tmp_path / "states") + os.sep) and "m.gguf" in a
    assert P.state_dir(str(tmp_path / "states"), str(model), str(binary)) == a
    model.write_bytes(b"x" * 11)                                   # another file under the same name
    assert P.state_dir(str(tmp_path / "states"), str(model), str(binary)) != a
    model.write_bytes(b"x" * 10)
    binary.write_bytes(b"other build")                             # another llama.cpp
    assert P.state_dir(str(tmp_path / "states"), str(model), str(binary)) != a


SYS = "You are the assistant ... (tools, rules)"


@pytest.mark.parametrize("name", ["assistant-chat", "assistant-job", "a", "x.y_z-1"])
def test_good_names(name):
    P.check_name(name)
    f = P.file_name(name, SYS)
    assert f.startswith(name + "@") and f.endswith(".bin")


@pytest.mark.parametrize("name", ["", "../x", "a/b", "A", "x" * 65, ".hidden", "a b", "a@b", None, 3])
def test_bad_names(name):
    with pytest.raises(P.StateError):
        P.check_name(name)


def test_one_file_per_name_and_system_prompt():
    assert P.file_name("assistant-job", SYS) == P.file_name("assistant-job", SYS)
    assert P.file_name("assistant-job", SYS) != P.file_name("assistant-job", SYS + " a new tool")
    assert P.file_name("assistant-job", SYS) != P.file_name("assistant-chat", SYS)


def _touch(path, mtime):
    path.write_bytes(b"k")
    os.utime(path, (mtime, mtime))


def test_a_prompt_saved_before_is_restored(tmp_path):
    d = tmp_path / "s"
    assert P.plan(str(d), "assistant-job", SYS) == P.Plan("save", P.file_name("assistant-job", SYS), [])  # no folder yet
    d.mkdir()
    _touch(d / P.file_name("assistant-job", SYS), 100)
    assert P.plan(str(d), "assistant-job", SYS).action == "restore"


def test_each_name_keeps_its_last_few_prompts_the_least_recently_used_goes(tmp_path, monkeypatch):
    # owner 2026-12-12: "je tool die letzten fünf unique system prompts" -- switching tools back and forth stays fast
    monkeypatch.setenv("AI_SERVE_PROMPT_STATES_KEEP", "3")
    d = tmp_path / "s"
    d.mkdir()
    for i in range(3):
        _touch(d / P.file_name("assistant-job", f"prompt {i}"), 100 + i)
    _touch(d / P.file_name("assistant-chat", "other"), 1)                 # another name is never touched
    plan = P.plan(str(d), "assistant-job", "prompt 3")
    assert plan.action == "save" and plan.drop == [P.file_name("assistant-job", "prompt 0")]
    assert P.plan(str(d), "assistant-job", "prompt 0").action == "restore"   # still there until a save replaced it


def test_how_many_are_kept(monkeypatch):
    monkeypatch.delenv("AI_SERVE_PROMPT_STATES_KEEP", raising=False)
    assert P.keep() == P.DEFAULT_KEEP
    for v, want in (("10", 10), ("1", 1), ("0", 1), ("99", P.MAX_KEEP), ("x", P.DEFAULT_KEEP)):
        monkeypatch.setenv("AI_SERVE_PROMPT_STATES_KEEP", v)
        assert P.keep() == want


def test_at_most_so_many_names_per_model(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    for i in range(P.MAX_NAMES):
        _touch(d / P.file_name(f"n{i}", SYS), 1)
    assert P.plan(str(d), "n0", "a changed prompt").action == "save"      # a known name may save another prompt
    with pytest.raises(P.StateError, match="at most"):
        P.plan(str(d), "one-more", SYS)                                  # never deletes another name to make room


@pytest.mark.parametrize("n_saved,prompt_n,cache_n,ok", [
    (9011, 9010, 0, True), (9010, 9010, 0, True),                 # this call's prompt (+ its one token)
    (9023, 12, 9010, True),                                       # read on top of a restored state
    (9500, 9010, 0, False), (400, 9010, 0, False),                # another request came in between
])
def test_only_what_this_call_read_is_kept(n_saved, prompt_n, cache_n, ok):
    # privacy: a saved state may only ever hold the warmed system prompt, never someone's conversation
    assert P.saved_is_ours(n_saved, prompt_n, cache_n) is ok


def test_only_a_system_prompt_and_a_short_placeholder_are_warmed():
    ok = [{"role": "system", "content": "You are ..." * 500}, {"role": "user", "content": "."}]
    assert P.check_messages(ok) == ok
    for bad in ([], [{"role": "user", "content": "."}],
                [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * (P.MAX_PLACEHOLDER + 1)}],
                [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "."}],
                [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "image_url"}]}], "x"):
        with pytest.raises(P.StateError):
            P.check_messages(bad)
