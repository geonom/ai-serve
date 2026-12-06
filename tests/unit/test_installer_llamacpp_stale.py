"""With --skip-llamacpp the setup says which llama-server ai-serve will use and warns when it is far behind the
newest release (Mac 2026-12-06: a fresh copy took Homebrew's build 9670 from PATH)."""
from installer import llamacpp as L


def test_build_number_from_old_and_new_version_lines():
    assert L.build_number("version: 9670 (91c631b21)\nbuilt with clang") == 9670
    assert L.build_number("version: 0.3.0-dev (build 13004, commit ca3d5a3e1)") == 13004
    assert L.build_number("something else") is None


def test_far_behind_gets_a_note_close_does_not():
    note = L.stale_note("/opt/homebrew/bin/llama-server", 9670, 13050)
    assert note and "9670" in note and "13050" in note and "LLAMA_SERVER_BIN" in note
    assert L.stale_note("x", 13000, 13050) is None
    assert L.stale_note("x", None, 13050) is None and L.stale_note("x", 9670, None) is None
