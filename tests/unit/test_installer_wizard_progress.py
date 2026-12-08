"""What the setup page shows while it works (owner's Mac test 2026-12-08: "keine großartige UX" -- Whisper and Iris
showed nothing for minutes): every step of the plan from the start, which is done, failed, running or waiting, how
long the running one runs, its last message, and its bar (estimated for a plugin's own downloads)."""
from installer import wizard


def states(snap):
    return [(s["label"], s["state"]) for s in snap["steps"]]


def test_the_whole_plan_is_there_from_the_start_and_each_step_has_its_state():
    r = wizard.PageReport()
    r.plan(["Python", "Whisper", "Iris", "Starting ai-serve"])
    assert states(r.snapshot()) == [("Python", "wait"), ("Whisper", "wait"), ("Iris", "wait"),
                                    ("Starting ai-serve", "wait")]
    r.step("Python")
    r.step("Whisper")
    r.log("fetching the model")
    r.progress("Whisper", 600_000_000, 1_500_000_000, estimated=True)
    snap = r.snapshot()
    assert states(snap) == [("Python", "done"), ("Whisper", "now"), ("Iris", "wait"), ("Starting ai-serve", "wait")]
    assert snap["bar"] == {"label": "Whisper", "done": 600_000_000, "total": 1_500_000_000, "estimated": True}
    assert snap["last"] == "fetching the model" and snap["elapsed"] >= 0 and snap["position"] == [2, 4]
    r.fail("Whisper", "no network")
    r.step("Iris")
    assert states(r.snapshot())[1] == ("Whisper", "failed") and r.snapshot()["bar"] is None   # a new step, no old bar
    r.step("Starting ai-serve")
    r.step("")                                   # the end
    assert states(r.snapshot()) == [("Python", "done"), ("Whisper", "failed"), ("Iris", "done"),
                                    ("Starting ai-serve", "done")]


def test_a_step_outside_the_plan_still_shows_and_the_last_message_skips_headings():
    r = wizard.PageReport()
    r.plan(["A"])
    r.step("Extra")
    r.log("")
    assert ("Extra", "now") in states(r.snapshot()) and r.snapshot()["last"] == ""
    r.log("plugins/x/setup.sh --download")
    r.step("A")
    assert r.snapshot()["last"] == ""            # a new step starts without the last one's message


def test_the_plan_carries_each_steps_size_for_the_time_left():
    # owner's Mac test 2026-12-08: "noch etwa 2 Min., insgesamt noch etwa 12 Min." -- the page reckons it from the
    # running step's pace and the sizes still to come
    r = wizard.PageReport()
    r.plan([("Python", 0), ("Whisper", 1.5), ("Iris", 5.5)])
    assert [(s["label"], s["gb"]) for s in r.snapshot()["steps"]] == [("Python", 0), ("Whisper", 1.5), ("Iris", 5.5)]
