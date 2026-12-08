"""Verified downloads for the installer: every file is checked against a sha256 it got from a source it trusts
(GitHub's release API, Hugging Face's paths-info API) before it is moved into place. stdlib only."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

UA = {"User-Agent": "ai-serve-installer"}


def github_auth(url: str) -> Optional[str]:
    """The Authorization header for GitHub's API when GITHUB_TOKEN is set (CI: the run's own token, else the shared
    runners hit the anonymous rate limit) -- only for https://api.github.com, never for any other host."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    u = urllib.parse.urlsplit(url)
    if token and u.scheme == "https" and u.hostname == "api.github.com" and u.port in (None, 443):
        return f"Bearer {token}"
    return None


def get_json(url: str, data: Optional[bytes] = None):
    req = urllib.request.Request(url, data=data, headers={**UA, "Accept": "application/json"})
    auth = github_auth(url)
    if auth:
        req.add_unredirected_header("Authorization", auth)   # not carried along to wherever a redirect points
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def hf_file(repo: str, path: str, revision: str = "main"):
    """(sha256, size) of a file on Hugging Face (its LFS oid), from HF's own API."""
    info = get_json(f"https://huggingface.co/api/models/{repo}/paths-info/{revision}",
                    data=urllib.parse.urlencode({"paths": path}).encode())
    lfs = (info[0].get("lfs") or {}) if isinstance(info, list) and info else {}
    if not lfs.get("oid"):
        raise SystemExit(f"{repo}/{path}: Hugging Face gives no checksum -- not downloading it unchecked")
    return lfs["oid"], int(lfs.get("size") or 0)


RETRIES = 8          # attempts in a row that bring no new bytes before giving up
CHUNK = 1 << 20


def _wait(failures: int) -> float:
    return min(30.0, 2.0 * 2 ** (failures - 1))      # 2, 4, 8, 16, 30 ... s


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha256: str, label: str, report=None, retries: int = RETRIES,
          sleep=time.sleep) -> None:
    """Download into `.part-<name>` next to dest, check the sha256 over the whole file, then move it into place.
    `report` (installer/steps.py) gets the progress; without one it is printed.

    Carries on where it broke off (2026-12-01: on a Mac a 4.7 GB model broke after ~600 MB with a TimeoutError and
    the next run began from zero): a broken connection is reopened with `Range: bytes=<have>-`; it gives up after
    `retries` attempts in a row that brought nothing (each received block resets the count) and keeps the part, so
    a new setup run continues it. A server ignoring Range (200) starts over; 416 on a complete part = only the
    check is left. A wrong checksum removes the part."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / f".part-{dest.name}"
    tty = sys.stdout.isatty() and report is None
    failures, shown = 0, -1
    while True:
        have = part.stat().st_size if part.exists() else 0
        headers = {**UA, **({"Range": f"bytes={have}-"} if have else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:      # Range ignored: the whole file again
                    have = 0
                total = have + int(r.headers.get("Content-Length") or 0)
                done = have
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        failures = 0
                        pct = done * 100 // total if total else 0
                        if report is not None:
                            report.progress(label, done, total)
                        elif total and (tty or pct // 10 > shown):
                            shown = pct // 10
                            print(f"\r  {label}: {done >> 20} / {total >> 20} MB ({pct} %)", end="" if tty else "\n",
                                  flush=True)
                if total and done < total:
                    raise ConnectionError(f"connection closed after {done} of {total} bytes")
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:            # nothing left to fetch: the part is complete
                break
            if e.code not in (408, 429) and e.code < 500:
                raise SystemExit(f"{label}: download refused ({e.code} {e.reason})")
            err: Exception = e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:   # timeouts, resets, short reads
            err = e
        failures += 1
        if failures > retries:
            raise SystemExit(f"{label}: download stopped ({err}) after {retries} attempts without progress -- "
                             f"{part.stat().st_size >> 20 if part.exists() else 0} MB are kept; run the setup again "
                             f"to continue")
        (report.log if report is not None else print)(f"  {label}: {err} -- trying again")
        sleep(_wait(failures))
    if tty:
        print()
    if _sha256(part) != sha256.lower():
        part.unlink(missing_ok=True)
        raise SystemExit(f"{label}: checksum mismatch -- nothing installed")
    part.chmod(0o644)
    part.replace(dest)


def hf_download(repo: str, path: str, dest: Path, report=None) -> None:
    if dest.exists():
        (report.log if report is not None else print)(f"  {dest.name}: already there")
        return
    sha, _ = hf_file(repo, path)
    fetch(f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(path)}", dest, sha, dest.name, report)
