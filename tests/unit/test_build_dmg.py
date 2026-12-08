"""packaging/build_dmg.py's pure parts: the app's Info.plist and the version macOS gets. The image itself is built and
started on GitHub's macOS runner (.github/workflows/macos-app.yml)."""
import plistlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging"))

import build_dmg as D  # noqa: E402


def test_version_from_changelog(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text("# Changes\n\n## v0.2.0-alpha (2026-12-06)\n\n## v0.1.0-alpha\n")
    assert D.version_of(tmp_path) == "0.2.0"


def test_version_without_changelog(tmp_path):
    assert D.version_of(tmp_path) == "0.0.0"


def test_info_plist_starts_the_launcher_without_dock_icon():
    p = plistlib.loads(D.info_plist("0.2.0", "abc1234", icon=False))
    assert p["CFBundleExecutable"] == "ai-serve"
    assert p["CFBundlePackageType"] == "APPL"
    assert p["CFBundleShortVersionString"] == "0.2.0" and p["CFBundleVersion"] == "abc1234"
    assert p["LSUIElement"] is True
    assert "CFBundleIconFile" not in p
    assert plistlib.loads(D.info_plist("1.0", "x", icon=True))["CFBundleIconFile"] == "ai-serve"


def test_launcher_is_where_the_plist_points():
    launcher = Path(D.HERE) / "macos" / "launcher"
    assert launcher.read_text().startswith("#!/bin/bash")
    assert launcher.stat().st_mode & 0o111


def test_launcher_hands_over_to_the_menu_bar_icon():
    text = (Path(D.HERE) / "macos" / "launcher").read_text()
    assert 'exec "$STATUS" --home "$DATA"' in text
    assert "MacOS/ai-serve-status" in text
    swift = (Path(D.HERE) / "macos" / "StatusItem.swift").read_text()
    assert "api/status" in swift and "api/gpu/status" in swift and "--once" in swift
