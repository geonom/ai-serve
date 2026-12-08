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


def test_the_apps_own_program_is_the_icon_and_starts_the_launcher_as_its_child():
    # owner's Mac test 2026-12-08: exec'd into from the launcher, the icon stayed invisible (5 of 5 starts); as a
    # child or started apart, it showed. So the Swift program is the app (CFBundleExecutable "ai-serve") and starts
    # the launcher; the launcher no longer execs anything.
    launcher = (Path(D.HERE) / "macos" / "launcher").read_text()
    assert "exec \"$STATUS\"" not in launcher and "ai-serve-status" not in launcher
    build = (Path(D.HERE) / "build_dmg.py").read_text()
    assert 'compile_status_item(arch, contents / "MacOS" / "ai-serve")' in build
    assert 'contents / "MacOS" / "ai-serve-launch"' in build
    swift = (Path(D.HERE) / "macos" / "StatusItem.swift").read_text()
    assert "Contents/MacOS/ai-serve-launch" in swift and "func startLauncher()" in swift
    swift = (Path(D.HERE) / "macos" / "StatusItem.swift").read_text()
    assert "api/status" in swift and "api/gpu/status" in swift and "--once" in swift


def test_a_tag_puts_the_images_on_its_release_and_nothing_else_may_write():
    # owner 2026-12-08: the disk images must be a public download -- a release's files are, an Actions artifact isn't
    import yaml
    wf = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github/workflows/macos-app.yml").read_text())
    assert wf["permissions"] == {"contents": "read"}                     # the workflow as a whole only reads
    job = wf["jobs"]["dmg"]
    assert job["permissions"] == {"contents": "write"}                  # the one job that attaches the images
    steps = job["steps"]
    names = [s.get("name", s.get("uses", "")) for s in steps]
    i = names.index("Attach the images to the tag's release")
    step = steps[i]
    assert step["if"] == "startsWith(github.ref, 'refs/tags/v')"       # a run by hand never publishes
    assert "gh release upload" in step["run"] and "dist/ai-serve-arm64.dmg" in step["run"]
    assert "x86_64" not in step["run"] and "--arch x86_64" not in str(wf)      # no Intel image (owner 2026-12-08)
    assert i > names.index("Start the app from its image (setup page answers)")   # only an image that started
    assert i < names.index("Menu bar icon stays up")                    # before the step a runner may refuse


def test_a_busy_disk_image_tool_is_asked_again_and_gives_up_after_a_few_tries():
    # 2026-12-08: on GitHub's runner `hdiutil create` failed once with "Resource busy" (the second image of a run)
    import subprocess
    calls, slept = [], []

    def run(cmd, check):
        calls.append(cmd)
        if len(calls) < 3:
            raise subprocess.CalledProcessError(1, cmd)
    D.create_image(["hdiutil", "create", "x"], run=run, sleep=slept.append)
    assert len(calls) == 3 and slept == [10, 10]
    calls.clear()

    def never(cmd, check):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)
    import pytest
    with pytest.raises(subprocess.CalledProcessError):
        D.create_image(["hdiutil", "create", "x"], run=never, sleep=lambda s: None)
    assert len(calls) == D.IMAGE_TRIES


def test_the_public_export_keeps_the_apps_own_bundle_id():
    # owner 2026-12-08: the public image's app was called io.github.owner.ai-serve -- the export turned the GitHub
    # name into its stand-in; the bundle id names the public repository's owner and must stay
    import pytest
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if not (scripts / "make_public.py").exists():
        pytest.skip("the export script isn't part of the public repository")
    sys.path.insert(0, str(scripts))
    import make_public
    assert D.BUNDLE_ID == "io.github.geonom.ai-serve"
    assert any(k in D.BUNDLE_ID for k in make_public.KEEP)


def test_the_read_me_in_the_image_is_german_with_its_umlauts_and_says_it_is_utf8():
    # owner 2026-12-08: "Oeffnen", "pruefen" -- written without umlauts; a byte order mark lets TextEdit and Quick
    # Look read the file as UTF-8
    text = D.README
    assert "Öffnen" in text and "prüfen" in text and "Oeffnen" not in text and "pruefen" not in text
    assert D.readme_bytes().startswith(b"\xef\xbb\xbf") and D.readme_bytes()[3:].decode("utf-8") == text


def test_the_icon_shows_up_while_the_setup_runs_and_the_runner_checks_it():
    # owner's Mac test 2026-12-08: during the setup's downloads there was no icon, and a closed tab left nothing
    here = Path(__file__).resolve().parents[2]
    launcher = (here / "packaging/macos/launcher").read_text()
    setup = launcher[launcher.index('if [ ! -f .setup-done ]'):launcher.index("else", launcher.index('if [ ! -f .setup-done ]'))]
    assert "trap 'kill \"$wiz\"" in setup              # stopped from outside: the page is told and withdraws its address
    swift = (here / "packaging/macos/StatusItem.swift").read_text()
    assert ".setup-url" in swift and ".setup-done" in swift and "Open the setup page" in swift
    wf = (here / ".github/workflows/macos-app.yml").read_text()
    assert 'grep -q "being set up"' in wf and 'test ! -f "$AI_SERVE_HOME/.setup-url"' in wf


def test_the_mac_app_keeps_downloaded_models_in_its_own_folder():
    # owner's Mac test 2026-12-08: Whisper's 1.5 GB landed in ~/.cache/huggingface -- deleting ai-serve would have
    # left it behind unseen. The app points Hugging Face's and torch's caches into its folder (one set beforehand wins)
    launcher = (Path(__file__).resolve().parents[2] / "packaging/macos/launcher").read_text()
    assert 'export HF_HOME="${HF_HOME:-$DATA/cache/huggingface}"' in launcher
    assert 'export TORCH_HOME="${TORCH_HOME:-$DATA/cache/torch}"' in launcher
    assert launcher.index("export HF_HOME") < launcher.index("installer/wizard.py")


def test_one_icon_per_folder_a_clear_menu_and_a_word_on_translocation():
    # owner's Mac test 2026-12-08: a second, invisible icon when opened again from a translocated copy; "beenden"
    # only stopped the gateway; translocated, the icon stayed invisible
    here = Path(__file__).resolve().parents[2]
    swift = (here / "packaging/macos/StatusItem.swift").read_text()
    assert ".status-icon.lock" in swift and "LOCK_EX | LOCK_NB" in swift
    assert '"ai-serve anhalten"' in swift and '"ai-serve beenden"), #selector(quitAll)' in swift
    assert "visible" in swift and "menu bar icon: created" in swift                  # app.log says if it shows
    launcher = (here / "packaging/macos/launcher").read_text()
    assert "*/AppTranslocation/*)" in launcher and "osascript" not in launcher   # logged; no dialog that was wrong
    assert "func offerMove()" in swift and '"--noqtn"' in swift                  # the app offers to move itself
    wf = (here / ".github/workflows/macos-app.yml").read_text()
    assert 'grep -q "another one runs"' in wf


def test_the_icon_logs_to_app_log_and_hands_its_settings_to_what_it_starts():
    # owner's Mac test of alpha.5: no "visible yes/no" in app.log any more; and ./ai-serve start from the menu
    # would not have had the launcher's HF_HOME (models in ~/.cache again)
    swift = (Path(__file__).resolve().parents[2] / "packaging/macos/StatusItem.swift").read_text()
    assert 'freopen(logs.appendingPathComponent("app.log").path, "a", stdout)' in swift
    for name in ("AI_SERVE_PACKAGE", "HF_HOME", "TORCH_HOME"):
        assert f'setenv("{name}"' in swift
    assert swift.index("freopen(") < swift.index("if !onlyOne()")


def test_an_update_replaces_the_running_version_and_the_moved_copy_starts():
    # owner's Mac test of alpha.6: the new app saw the running alpha.5, opened its dashboard and ended (no update);
    # after "Move" the copy in /Applications never started (macOS only activated the running instance)
    here = Path(__file__).resolve().parents[2]
    swift = (here / "packaging/macos/StatusItem.swift").read_text()
    assert "func replaceRunning()" in swift and '"stop", "--all"' in swift and "/usr/sbin/lsof" in swift
    assert swift.index("replaceRunning()") < swift.index("offerMove()")             # stop the old one, then move
    assert "/usr/bin/open -n" in swift and "openApplication(" not in swift
    assert "heruntergeladenen Image" in swift and "Papierkorb" in swift           # plain words, what happens
    assert ".just-updated" in swift and "func tellUpdated()" in swift
    launcher = (here / "packaging/macos/launcher").read_text()
    assert 'touch "$DATA/.just-updated"' in launcher
    assert "Touch ID" in D.README and "„ai-serve.app öffnen?“" in D.README       # the third question of macOS


def test_the_mac_app_names_another_running_ai_serve_and_offers_to_replace_it():
    # owner 2026-12-08: one ai-serve per user; the app beside a checkout mixed ports, plugins and memory
    swift = (Path(__file__).resolve().parents[2] / "packaging/macos/StatusItem.swift").read_text()
    assert ".ai-serve-running" in swift and '"--replace-other"' in swift and "func offerReplaceOther()" in swift


def test_models_in_the_shared_cache_are_linked_not_loaded_again():
    # owner's Mac test 2026-12-08: after the update Whisper's 1.5 GB came again (it lay in ~/.cache/huggingface)
    launcher = (Path(__file__).resolve().parents[2] / "packaging/macos/launcher").read_text()
    part = launcher[launcher.index('shared_hub="$HOME/.cache/huggingface/hub"'):]
    assert 'ln -s "$d"' in part and "mv " not in part.split("\nfi")[0]          # linked, never moved


def test_a_tagged_build_carries_its_release():
    # owner 2026-12-08: no version of ai-serve could be seen; the app said 0.2.0 (the changelog's last numbered one)
    assert D.app_version("v0.3.0-alpha.8", "0.2.0") == "0.3.0"
    assert D.app_version("", "0.2.0") == "0.2.0" and D.app_version("dev-abc1234", "0.2.0") == "0.2.0"
    wf = (Path(__file__).resolve().parents[2] / ".github/workflows/macos-app.yml").read_text()
    assert '--release "$RELEASE"' in wf and "GITHUB_REF_NAME" in wf
