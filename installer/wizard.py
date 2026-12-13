"""The graphical setup: a small server on 127.0.0.1 with a setup page in the browser (owner, 2026-11-05). Started by the
double-click packages (packaging/) or by hand: `python installer/wizard.py`. Python standard library only -- it
runs before ai-serve's own environment exists and sets that up as its first step.

The page shows what this machine has and the suggested offers (installer/offers.py), takes a choice, runs the same
steps as `./ai-serve setup` (installer/steps.py) with live progress, then starts ai-serve and hands over to the
dashboard. Who may call it: installer/wizard_rules.py (host, origin, token, JSON only)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from installer import cli  # noqa: E402
from installer import offers as O  # noqa: E402
from installer import steps as S  # noqa: E402
from installer import wizard_rules as W  # noqa: E402

SETUP_DONE = HERE / ".setup-done"   # written after a successful run
SETUP_URL = HERE / ".setup-url"     # the page's address while it runs (for the Mac's menu bar icon), this user only
PAGE_DIR = Path(__file__).resolve().parent / "wizard_page"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}


class PageReport(S.Report):
    """Keeps what the steps report for the page: the whole plan with each step's state (done / failed / now / wait),
    how long the running step runs, its last message, one progress bar, and the last lines for "Details"."""

    def __init__(self):
        self.lock = threading.Lock()
        self.lines = deque(maxlen=300)
        self.current = ""
        self.offer = ""
        self.bar = None
        self.finished = []
        self.failed = set()
        self.planned = []
        self.sizes = {}
        self.started = time.monotonic()
        self.last = ""

    def plan(self, items):
        """The steps to come: labels, or (label, GB it downloads) -- the page reckons the time left from them."""
        with self.lock:
            pairs = [(x, 0) if isinstance(x, str) else (x[0], x[1] or 0) for x in items]
            self.planned = [x for x, _ in pairs if x]
            self.sizes = {x: gb for x, gb in pairs if x}

    def step(self, label):
        with self.lock:
            if self.current:
                self.finished.append(self.current)
            self.current, self.bar, self.last = label, None, ""
            self.started = time.monotonic()
            if label:
                self.lines.append(f"== {label}")

    def log(self, text):
        with self.lock:
            self.lines.append(text)
            if self.current and text.strip() and not text.startswith("plugins/"):
                self.last = text.strip()[:200]

    def progress(self, label, done, total, estimated=False):
        with self.lock:
            self.bar = {"label": label, "done": done, "total": total, "estimated": bool(estimated)}

    def fail(self, label, msg):
        with self.lock:
            self.failed.add(label)
            self.lines.append(f"!! {label}: {msg}")

    def snapshot(self):
        with self.lock:
            labels = list(self.planned)
            for x in self.finished + [self.current]:
                if x and x not in labels:
                    labels.append(x)

            def state(x):
                if x in self.failed:
                    return "failed"
                if x == self.current:
                    return "now"
                return "done" if x in self.finished else "wait"
            steps = [{"label": x, "state": state(x), "gb": self.sizes.get(x, 0)} for x in labels]
            now = [i for i, st in enumerate(steps) if st["state"] == "now"]
            return {"step": self.current, "offer": self.offer, "finished": list(self.finished), "steps": steps,
                    "position": [now[0] + 1, len(steps)] if now else None,
                    "elapsed": int(time.monotonic() - self.started), "last": self.last,
                    "bar": self.bar, "log": list(self.lines)[-80:]}


class Wizard:
    def __init__(self, skip_core: bool = False):
        self.token = W.make_token()
        self.machine = cli.machine()
        self.job = W.Job()
        self.report = PageReport()
        self.skip_core = skip_core
        self.closing = threading.Event()

    def state(self) -> dict:
        m = self.machine
        rec = {oid: (yes, why) for oid, yes, why in O.recommend(m)}
        cpu = {oid: (yes, why) for oid, yes, why in O.cpu_profile(m)}
        rows = []
        for o in O.offers(m):
            ok, reason = W.available(o, m)
            yes, why = rec[o.id]
            in_cpu, cpu_why = cpu[o.id]
            rows.append({"id": o.id, "label": o.label, "what": o.what, "size_gb": o.size_gb, "license": o.license,
                         "suggested": yes and ok, "why": why if ok else reason, "available": ok,
                         "cpu": in_cpu and ok, "cpu_why": cpu_why if ok else reason})
        return {"machine": O.describe(m), "disk_free_gb": round(m.disk_free_gb, 1),
                "reserve_gb": O.DISK_RESERVE_GB, "offers": rows, "groups": O.exclusive_groups(),
                "job": {"state": self.job.state, "error": self.job.error, **self.report.snapshot()},
                "gateway": {"running": cli.running(), "url": f"http://localhost:{cli.gateway_port()}/"}}

    def install(self, ids):
        picked = [o for o in O.offers(self.machine) if o.id in ids]
        r = self.report
        r.plan(([] if self.skip_core else [("ai-serve's Python environment", 0.3)]) + [("llama.cpp for this machine", 0.1)]
               + [(o.label, o.size_gb) for o in picked] + [("Starting ai-serve", 0)])
        try:
            if not self.skip_core:
                S.core_environment(r)
            missing = S.install(picked, r, before_each=lambda oid: setattr(r, "offer", oid))
            r.step("Starting ai-serve")
            r.offer = ""
            if not cli.running():
                cli.start(background=True)
            if not cli.running():
                raise RuntimeError("ai-serve didn't start -- see logs/launcher.log")
            r.step("")
            SETUP_DONE.touch()   # the packages open the dashboard instead of this page from now on
            if missing:          # the rest runs; the page shows what is missing and how to add it
                r.log(f"!! {missing}")
                self.job.end(ok=False, error=missing)
            else:
                self.job.end(ok=True)
        except BaseException as e:   # SystemExit from the download checks too
            msg = str(e) or type(e).__name__
            r.log(f"!! {msg}")
            self.job.end(ok=False, error=msg)


def handler_for(wiz: Wizard, port_box: list):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ai-serve-setup"

        def log_message(self, *a):   # no request log: the URL holds nothing secret, but keep the terminal quiet
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, data):
            self._send(code, json.dumps(data).encode())

        def _gate(self, method) -> bool:
            path = self.path.split("?", 1)[0]
            why = W.check_request(method, path, dict(self.headers), wiz.token, port_box[0])
            if why:
                self._json(404 if why == "not found" else 403, {"error": why})
                return False
            return True

        def do_GET(self):
            if not self._gate("GET"):
                return
            path = self.path.split("?", 1)[0]
            if path in W.STATIC:
                f = PAGE_DIR / W.STATIC[path]
                self._send(200, f.read_bytes(), TYPES[f.suffix])
            else:
                self._json(200, wiz.state())

        def do_POST(self):
            if not self._gate("POST"):
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > W.MAX_BODY:
                self._json(413, {"error": "request too large"})
                return
            body = self.rfile.read(n)
            path = self.path.split("?", 1)[0]
            if path == "/api/finish":
                self._json(200, {"ok": True})
                wiz.closing.set()
                return
            try:
                ids = W.parse_choice(body, wiz.machine)
            except ValueError as e:
                self._json(400, {"error": str(e)})
                return
            if not wiz.job.begin():
                self._json(409, {"error": "the setup runs already" if wiz.job.state == "running" else "already done"})
                return
            threading.Thread(target=wiz.install, args=(ids,), daemon=True).start()
            self._json(202, {"ok": True})

        do_PUT = do_DELETE = do_PATCH = lambda self: self._json(405, {"error": "not allowed"})

    return Handler


def announce(url: str, path: Path = SETUP_URL) -> None:
    """The page's address with its token, readable by this user only (a leftover file is narrowed first)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (url + "\n").encode())
    finally:
        os.close(fd)


def withdraw(path: Path = SETUP_URL) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ai-serve's graphical setup")
    ap.add_argument("--no-browser", action="store_true", help="only print the address")
    ap.add_argument("--skip-core", action="store_true", help="ai-serve's own environment exists already")
    ap.add_argument("--url-file", type=Path, default=SETUP_URL, help=argparse.SUPPRESS)   # tests
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # stopped from outside: still withdraw the address
    wiz = Wizard(skip_core=a.skip_core)
    port_box = [0]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(wiz, port_box))
    port_box[0] = srv.server_address[1]
    url = f"http://127.0.0.1:{port_box[0]}/#t={wiz.token}"
    print(f"ai-serve setup: {url}", flush=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # inside the try: a SIGTERM right after the file is written still reaches the finally that withdraws it
        # (CI 2026-12-13: the page was stopped between the two and its address stayed behind)
        announce(url, a.url_file)
        if not a.no_browser:
            webbrowser.open(url)
        while not wiz.closing.wait(1):
            pass
        time.sleep(1)   # let the last answer reach the page
    except KeyboardInterrupt:
        pass
    finally:
        withdraw(a.url_file)
    srv.shutdown()
    return 0


if __name__ == "__main__":
    # a dead route (an IPv6 address nothing gets through) can't hang a download: sdk/netfix (also in every plugin)
    from sdk.netfix import sitecustomize as _netfix
    _netfix.install()
    sys.exit(main())
