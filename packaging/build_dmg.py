#!/usr/bin/env python3
"""Build ai-serve's disk image for macOS: ai-serve.app, which installs ai-serve into ~/Library/Application Support/ai-serve
and opens the setup page in the browser (packaging/macos/launcher) -- the Mac counterpart of build_appimage.py. Inside:
a standalone Python for the setup page (python-build-standalone), uv for ai-serve's own environments, and the ai-serve
tree. Every download is checked against the sha256 GitHub's release API gives for it. stdlib only.

    packaging/build_dmg.py --tree <ai-serve tree> [--out dist] [--app-only]      (Apple Silicon only, owner 2026-12-08)

The image is not signed with an Apple Developer ID (owner 2026-12-08: unsigned first); the app is signed ad hoc, so
macOS asks once: System Settings -> Privacy & Security -> "Open Anyway". The .dmg needs macOS (hdiutil, codesign);
--app-only builds just ai-serve.app, also on Linux, then without the menu bar icon (packaging/macos/StatusItem.swift,
compiled with swiftc). An icon is made from ai-serve.svg when rsvg-convert and iconutil are there.
"""
from __future__ import annotations

import argparse
import datetime
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_appimage as B  # noqa: E402   asset/get/unpack/copy_tree, the same pinned uv and Python

TRIPLES = {"arm64": "aarch64-apple-darwin"}   # no Intel image: no GPU memory and no MLX for the offers there
BUNDLE_ID = "io.github.geonom.ai-serve"
MIN_MACOS = "11.0"

README = """\
ai-serve -- local AI models and apps on your own computer

1. Drag ai-serve onto Applications.
2. Open it. The first time, macOS says it can't check the app (it isn't signed with an Apple Developer ID).
   In that message, click "Done" WITH THE MOUSE -- don't press Enter: the blue button is "Move to Bin".
   Then System Settings -> Privacy & Security -> scroll down -> "Open Anyway" next to "ai-serve.app was
   blocked". macOS asks once more ("Open ai-serve.app?"): "Open Anyway" again, then Touch ID or your password.
   (Opened from somewhere else, ai-serve offers to move itself to Applications.)
3. The setup page opens in your browser, then the dashboard. A small icon in the menu bar (top right) shows
   whether ai-serve runs and what it is doing; there it can be paused and quit.

ai-serve lives in ~/Library/Application Support/ai-serve (log: logs/app.log there).
Plugins are fetched with git: if macOS offers to install the "command line developer tools", say yes.

---

ai-serve -- lokale KI-Modelle und Apps auf dem eigenen Rechner

1. ai-serve auf „Applications“ (Programme) ziehen.
2. Öffnen. Beim ersten Mal meldet macOS, dass es die App nicht prüfen kann (keine Apple-Developer-Signatur).
   In dieser Meldung MIT DER MAUS auf „Fertig“ klicken – nicht Enter drücken: Der blaue Knopf ist
   „In den Papierkorb legen“.
   Dann Systemeinstellungen -> Datenschutz & Sicherheit -> nach unten -> bei „ai-serve.app wurde blockiert“
   auf „Dennoch öffnen“ klicken. macOS fragt noch einmal („ai-serve.app öffnen?“): wieder „Dennoch öffnen“,
   dann Touch ID oder das Passwort. (Von woanders geöffnet, bietet ai-serve an, sich nach
   „Programme“ zu verschieben.)
3. Die Einrichtungsseite öffnet sich im Browser, danach das Dashboard. Ein kleines Symbol oben rechts in der
   Menüleiste zeigt, ob ai-serve läuft und was es gerade tut; dort lässt es sich anhalten und beenden.

ai-serve liegt in ~/Library/Application Support/ai-serve (Protokoll: logs/app.log dort).
Plugins werden mit git geholt: bietet macOS die „Befehlszeilen-Entwicklerwerkzeuge“ an, mit Ja bestätigen.
"""


IMAGE_TRIES = 4


def create_image(cmd, run=subprocess.run, sleep=None) -> None:
    """`hdiutil create`, asked again when it fails: on GitHub's runner it sometimes answers "Resource busy" (something
    else, e.g. Spotlight, holds the fresh folder for a moment) -- seen 2026-12-08 on the second image of a run."""
    import time
    sleep = sleep or time.sleep
    for i in range(IMAGE_TRIES):
        try:
            run(cmd, check=True)
            return
        except subprocess.CalledProcessError:
            if i == IMAGE_TRIES - 1:
                raise
            print(f"hdiutil failed, trying again in 10 s ({i + 2}/{IMAGE_TRIES})", flush=True)
            sleep(10)


def readme_bytes() -> bytes:
    """The image's read-me as UTF-8 with a byte order mark, so TextEdit and Quick Look don't guess another encoding."""
    return b"\xef\xbb\xbf" + README.encode("utf-8")


def version_of(tree: Path) -> str:
    """The newest release in the tree's CHANGELOG.md as macOS wants it (digits and dots: v0.2.0-alpha -> 0.2.0)."""
    try:
        text = (tree / "CHANGELOG.md").read_text(encoding="utf-8")
    except OSError:
        return "0.0.0"
    m = re.search(r"^## v(\d+(?:\.\d+){0,2})", text, re.M)
    return m.group(1) if m else "0.0.0"


def info_plist(version: str, build: str, icon: bool) -> bytes:
    d = {
        "CFBundleName": "ai-serve",
        "CFBundleDisplayName": "ai-serve",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleExecutable": "ai-serve",
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": build,
        "LSMinimumSystemVersion": MIN_MACOS,
        # a starter, no window of its own: the pages open in the browser, so no Dock icon that never answers
        "LSUIElement": True,
        "NSHumanReadableCopyright": "AGPL-3.0",
    }
    if icon:
        d["CFBundleIconFile"] = "ai-serve"
    return plistlib.dumps(d)


def make_icns(svg: Path, dest: Path) -> bool:
    """ai-serve.svg -> ai-serve.icns; False (no icon) when rsvg-convert or iconutil is missing."""
    if not (shutil.which("rsvg-convert") and shutil.which("iconutil")):
        print("no rsvg-convert/iconutil: the app gets no icon of its own")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "ai-serve.iconset"
        iconset.mkdir()
        for px in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = f"icon_{px}x{px}{'@2x' if scale == 2 else ''}.png"
                subprocess.run(["rsvg-convert", "-w", str(px * scale), "-h", str(px * scale), "-o",
                                str(iconset / name), str(svg)], check=True)
        subprocess.run(["iconutil", "-c", "icns", "-o", str(dest), str(iconset)], check=True)
    return True


def compile_status_item(arch: str, dest: Path) -> bool:
    """The menu bar icon (packaging/macos/StatusItem.swift) for `arch`; False when swiftc is missing (not on a Mac)."""
    if not shutil.which("swiftc"):
        print("no swiftc: the app gets no menu bar icon")
        return False
    subprocess.run(["swiftc", "-O", "-swift-version", "5", "-target", f"{arch}-apple-macos{MIN_MACOS}",
                    "-framework", "AppKit", "-framework", "UserNotifications", "-o", str(dest), str(HERE / "macos" / "StatusItem.swift")], check=True)
    return True


def app_version(release: str, fallback: str) -> str:
    """macOS's version (digits and dots) from a release tag like v0.3.0-alpha.8, else the changelog's."""
    m = re.match(r"^v?(\d+(?:\.\d+){0,2})", release or "")
    return m.group(1) if m else fallback


def build_app(tree: Path, arch: str, cache: Path, into: Path, release: str = "") -> tuple[Path, str]:
    """ai-serve.app inside `into`; returns (its path, the stamp written into it)."""
    triple = TRIPLES[arch]
    uv = B.get(cache, "astral-sh/uv", B.UV_TAG, f"uv-{triple}.tar.gz")
    py = B.get(cache, "astral-sh/python-build-standalone", B.PYTHON_TAG,
               f"cpython-{B.PYTHON_VERSION}+{B.PYTHON_TAG}-{triple}-install_only_stripped.tar.gz")
    app = into / "ai-serve.app"
    contents = app / "Contents"
    res = contents / "Resources"
    (contents / "MacOS").mkdir(parents=True)
    B.unpack(py, res)                                   # -> Resources/python
    with tempfile.TemporaryDirectory() as tmp:
        B.unpack(uv, Path(tmp))
        (res / "bin").mkdir()
        shutil.copy2(Path(tmp) / f"uv-{triple}" / "uv", res / "bin" / "uv")
    rev = B.copy_tree(tree, res / "ai-serve")
    stamp = f"{rev} {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    (res / "ai-serve" / ".bundle").write_text(stamp + "\n")
    if release:   # the dashboard shows it (backend/release.py reads RELEASE in ai-serve's folder)
        (res / "ai-serve" / "RELEASE").write_text(release + "\n")
    # the app's own program is the menu bar icon (Swift); it starts the launcher as its child -- exec'd into from the
    # launcher, its icon stayed invisible (owner's Mac test 2026-12-08)
    launcher = contents / "MacOS" / "ai-serve-launch"
    shutil.copy2(HERE / "macos" / "launcher", launcher)
    launcher.chmod(0o755)
    compile_status_item(arch, contents / "MacOS" / "ai-serve")
    icon = make_icns(HERE / "ai-serve.svg", res / "ai-serve.icns")
    (contents / "Info.plist").write_bytes(info_plist(app_version(release, version_of(tree)), rev, icon))
    (contents / "PkgInfo").write_text("APPL????")
    return app, stamp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tree", required=True, type=Path, help="the ai-serve tree to package")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    ap.add_argument("--arch", default="arm64", choices=sorted(TRIPLES))
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "ai-serve-build")
    ap.add_argument("--app-only", action="store_true", help="only ai-serve.app, no .dmg (works on Linux too)")
    ap.add_argument("--release", default="", help="the release this build is, e.g. v0.3.0-alpha.8 (shown in the dashboard)")
    a = ap.parse_args(argv)
    tree = a.tree.resolve()
    if not (tree / "installer" / "wizard.py").is_file():
        raise SystemExit(f"{tree} doesn't look like an ai-serve tree (installer/wizard.py is missing)")
    if not a.app_only and not all(shutil.which(t) for t in ("hdiutil", "codesign", "swiftc")):
        raise SystemExit("a .dmg needs macOS (hdiutil, codesign, swiftc from Xcode's command line tools) -- "
                         "--app-only builds just ai-serve.app")
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out.resolve()

    if a.app_only:
        target = out / f"ai-serve-{a.arch}.app"
        if target.exists():
            raise SystemExit(f"{target} exists already -- remove it first")
        with tempfile.TemporaryDirectory(prefix="ai-serve-app-", dir=out) as tmp:
            app, stamp = build_app(tree, a.arch, a.cache, Path(tmp), a.release)
            app.rename(target)
        print(f"{target}  ({stamp})")
        return 0

    with tempfile.TemporaryDirectory(prefix="ai-serve-dmg-") as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        app, stamp = build_app(tree, a.arch, a.cache, stage, a.release)
        # ad hoc: no Apple Developer ID; Apple Silicon runs nothing unsigned, and a sealed bundle is checked as one
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
        os.symlink("/Applications", stage / "Applications")
        (stage / "Read me first.txt").write_bytes(readme_bytes())
        target = out / f"ai-serve-{a.arch}.dmg"
        create_image(["hdiutil", "create", "-volname", "ai-serve", "-srcfolder", str(stage), "-fs", "HFS+",
                      "-format", "UDZO", "-ov", str(target)])
    print(f"{target}  ({target.stat().st_size >> 20} MB, {stamp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
