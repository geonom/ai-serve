"""Notices for the person at the machine (owner 2026-12-13): what the menu bar icon (and later a Linux/Windows
counterpart) may show as a system notification. backend/notice_rules.py, pure."""
import pytest

from backend import notice_rules as N


def cand(key, kind="needs_you", source="mail", text="Something", count=1):
    return N.Candidate(source=source, kind=kind, key=key, text=text, count=count)


# ---------------------------------------------------------------- what a plugin may say

def test_a_plugins_notices_are_checked():
    raw = {"notices": [
        {"key": "send-1", "kind": "needs_you", "text": "  A mail\nwaits for your yes  "},
        {"key": "job-7", "kind": "done", "text": "Your video is ready"},
        {"key": "x", "kind": "advert", "text": "Buy"},                       # unknown kind
        {"key": "bad key!", "kind": "done", "text": "x"},                    # key not plain
        {"key": "y", "kind": "done", "text": ""},                            # nothing to say
        "nonsense",
    ]}
    got, errors = N.from_plugin("mail", raw)
    assert [(c.key, c.kind, c.text, c.source) for c in got] == [
        ("send-1", "needs_you", "A mail waits for your yes", "mail"), ("job-7", "done", "Your video is ready", "mail")]
    assert len(errors) == 4


def test_a_plugins_text_is_short_plain_and_without_links():
    raw = {"notices": [{"key": "a", "kind": "problem", "count": 3,
                        "text": "Disk \x1b[31mfull\x07, see https://evil.example/x?y=1 " + "z" * 400}]}
    [c], _ = N.from_plugin("p", raw)
    assert "\x1b" not in c.text and "\x07" not in c.text and "://" not in c.text and "evil" not in c.text
    assert len(c.text) <= N.TEXT_MAX and c.count == 3


def test_a_plugin_cant_flood_the_list():
    raw = {"notices": [{"key": f"k{i}", "kind": "done", "text": "t"} for i in range(50)]}
    got, errors = N.from_plugin("p", raw)
    assert len(got) == N.MAX_PER_PLUGIN and errors
    assert N.from_plugin("p", "junk") == ([], ["p: notices: {\"notices\": [ ... ]} expected"])


# ---------------------------------------------------------------- what ai-serve itself has waiting

def test_a_tool_waiting_for_a_yes_names_no_arguments():
    confs = [{"id": "c1", "tool": "send_mail", "plugin": "mail", "arguments": {"to": "x@y.z", "subject": "Secret"},
              "state": "pending"}]
    [c] = N.from_confirmations(confs, {"mail": "Mail"})
    assert c.kind == "needs_you" and c.source == "mail" and c.key == "confirm:c1"
    assert "send_mail" in c.text and "Mail" in c.text
    assert "x@y.z" not in c.text and "Secret" not in c.text
    assert N.from_confirmations([{**confs[0], "state": "done"}], {}) == []


def test_a_setup_waiting_for_a_yes():
    jobs = [{"id": "j1", "folder": "ai-serve-splash", "state": "awaiting_confirmation"},
            {"id": "j2", "folder": "ai-serve-mail", "state": "setting_up"}]
    [c] = N.from_install_jobs(jobs)
    assert c.kind == "needs_you" and c.source == "ai-serve" and c.key == "install:j1" and "ai-serve-splash" in c.text


# ---------------------------------------------------------------- the board: what pops up

def test_waiting_for_you_pops_up_and_goes_when_answered():
    b = N.Board()
    b.update([cand("confirm:c1")], now=0)
    [n] = b.notices()
    assert n["notify"] is True and n["kind"] == "needs_you" and n["id"] == 1
    b.update([cand("confirm:c1")], now=5)
    assert [x["id"] for x in b.notices()] == [1]                          # the same notice, not a new one
    b.update([], now=10)
    assert b.notices() == []


def test_one_source_pops_up_at_most_once_a_minute_for_waiting():
    b = N.Board()
    b.update([cand("a")], now=0)
    b.update([cand("a"), cand("b")], now=10)
    b.update([cand("a"), cand("b"), cand("c", source="other")], now=20)
    by = {n["key"]: n for n in b.notices()}
    assert by["a"]["notify"] and not by["b"]["notify"] and by["c"]["notify"]   # b is listed, but quiet
    b.update([cand("a"), cand("b"), cand("d")], now=80)
    assert {n["key"]: n for n in b.notices()}["d"]["notify"]


def test_done_and_problems_at_most_once_in_ten_minutes_per_source():
    b = N.Board()
    b.update([cand("j1", kind="done")], now=0)
    b.update([cand("j1", kind="done"), cand("j2", kind="done")], now=60)
    by = {n["key"]: n for n in b.notices()}
    assert by["j1"]["notify"] and not by["j2"]["notify"]
    b.update([cand("j3", kind="done")], now=601)
    assert {n["key"]: n for n in b.notices()}["j3"]["notify"]


def test_a_problem_pops_up_only_once_it_happened_again():
    b = N.Board()
    b.update([cand("crash", kind="problem", count=1)], now=0)
    [n] = b.notices()
    assert n["notify"] is False
    b.update([cand("crash", kind="problem", count=2)], now=30)
    [n2] = b.notices()
    assert n2["notify"] is True and n2["id"] != n["id"]                  # a new id: clients pop up what they haven't shown


def test_a_cause_that_comes_back_doesnt_pop_up_again_soon():
    b = N.Board()
    b.update([cand("crash", kind="problem", count=2)], now=0)
    b.update([], now=60)
    b.update([cand("crash", kind="problem", count=3)], now=120)
    [n] = b.notices()
    assert n["notify"] is False
    b.update([], now=700)
    b.update([cand("crash", kind="problem", count=4)], now=1300)
    assert b.notices()[0]["notify"] is True


def test_a_muted_source_is_listed_but_never_pops_up():
    b = N.Board()
    b.update([cand("a", source="mail"), cand("b", source="brain")], now=0, settings=N.Settings(muted=("mail",)))
    by = {n["source"]: n for n in b.notices()}
    assert by["mail"]["notify"] is False and by["mail"]["allowed"] is False and by["brain"]["notify"] is True


def test_kinds_switched_off_and_all_off():
    b = N.Board()
    b.update([cand("a", kind="done"), cand("b", source="x")], now=0, settings=N.Settings(kinds=("needs_you",)))
    assert {n["key"]: n["notify"] for n in b.notices()} == {"a": False, "b": True}
    b = N.Board()
    b.update([cand("a"), cand("b", source="x")], now=0, settings=N.Settings(enabled=False))
    assert [n["notify"] for n in b.notices()] == [False, False]


def test_settings_are_checked():
    assert N.parse_settings(None) == N.Settings()
    s = N.parse_settings({"enabled": True, "kinds": ["problem", "needs_you"], "muted": ["mail", "mail"]})
    assert s.kinds == ("needs_you", "problem") and s.muted == ("mail",)
    for bad in ({"enabled": "yes"}, {"kinds": ["advert"]}, {"muted": ["../x"]}, {"other": 1}, [], {"kinds": "done"}):
        with pytest.raises(ValueError):
            N.parse_settings(bad)
    assert N.parse_settings(s.public()) == s


def test_the_list_is_newest_first_and_bounded():
    b = N.Board()
    b.update([cand(f"k{i}", source=f"s{i}") for i in range(N.MAX_NOTICES + 20)], now=0)
    got = b.notices()
    assert len(got) == N.MAX_NOTICES
    assert got == sorted(got, key=lambda n: -n["id"])


@pytest.mark.parametrize("kind", N.KINDS)
def test_every_kind_has_its_window(kind):
    assert N.WINDOW_S[kind] > 0


def test_since_is_when_it_came_about_never_in_the_future():
    got, _ = N.from_plugin("p", {"notices": [{"key": "a", "kind": "done", "text": "t", "since": 1000},
                                             {"key": "b", "kind": "done", "text": "t", "since": 9999},
                                             {"key": "c", "kind": "done", "text": "t", "since": "soon"},
                                             {"key": "d", "kind": "done", "text": "t", "since": True}]})
    b = N.Board()
    b.update(got, now=5000)
    assert {n["key"]: n["since"] for n in b.notices()} == {"a": 1000, "b": 5000, "c": 5000, "d": 5000}
    [c] = N.from_confirmations([{"id": "x", "tool": "t", "plugin": "p", "state": "pending", "created_at": 42.0}], {})
    assert c.since == 42.0
    [j] = N.from_install_jobs([{"id": "j", "folder": "f", "state": "awaiting_confirmation", "created": 7.0}])
    assert j.since == 7.0


def test_all_sources_together_pop_up_at_most_three_in_ten_minutes_and_ten_an_hour():
    b = N.Board()
    b.update([cand(f"k{i}", source=f"s{i}") for i in range(6)], now=0)
    assert sum(n["notify"] for n in b.notices()) == 3                     # the other three are listed, quiet
    popped = 3
    keys = [f"k{i}" for i in range(6)]
    for minute in range(1, 61):
        keys.append(f"m{minute}")
        b.update([cand(k, source=k) for k in keys], now=minute * 60)
        popped = sum(1 for n in b.notices() if n["notify"])
    assert popped <= 10


def test_a_client_never_shows_a_burst():
    assert N.collapse([]) == []
    assert N.collapse([{"source_name": "Mail", "text": "A mail waits"}]) == [{"title": "Mail", "text": "A mail waits"}]
    [one] = N.collapse([{"text": "a"}, {"text": "b"}, {"text": "c"}])
    assert "3 new notices" in one["text"]
