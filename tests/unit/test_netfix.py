"""sdk/netfix/sitecustomize.py: a dead route (2026-12-09: this machine's IPv6) must not hang a plugin's downloads.
Logic with stand-in sockets; one real Python process with the folder on PYTHONPATH, against a loopback server."""
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import http.server
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "sdk" / "netfix" / "sitecustomize.py"


def load(state_file):
    spec = importlib.util.spec_from_file_location("netfix_under_test", FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # not named "sitecustomize": nothing is installed
    mod.STATE_FILE = str(state_file)
    return mod


@pytest.fixture
def nf(tmp_path):
    return load(tmp_path / "state.json")


V6A = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2600::a", 443, 0, 0))
V6B = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2600::b", 443, 0, 0))
V4C = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("13.37.0.65", 443))


class Opener:
    def __init__(self, dead=(), refused=()):
        self.dead, self.refused, self.tried = set(dead), set(refused), []

    def __call__(self, info, timeout, source):
        self.tried.append((info[4][0], timeout))
        if info[4][0] in self.dead:
            raise TimeoutError("timed out")
        if info[4][0] in self.refused:
            raise ConnectionRefusedError(111, "refused")
        return Sock(info[4][0])


class Sock:
    def __init__(self, addr):
        self.addr, self.timeout = addr, "unset"

    def settimeout(self, t):
        self.timeout = t


def resolver(*infos):
    return lambda *a, **k: list(infos)


def test_a_dead_ipv6_falls_to_ipv4_after_one_short_try(nf):
    op = Opener(dead={"2600::a", "2600::b"})
    s = nf.connect(("h", 443), 60, resolve=resolver(V6A, V6B, V4C), open_socket=op)
    assert s.addr == "13.37.0.65"
    assert op.tried == [("2600::a", nf.CONNECT_S), ("13.37.0.65", nf.CONNECT_S)]
    assert s.timeout == 60                                   # the caller's timeout once connected


def test_a_working_ipv6_is_used_as_before(nf):
    op = Opener()
    assert nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op).addr == "2600::a"


def test_a_timed_out_family_goes_last_until_it_answers_again(nf):
    op = Opener(dead={"2600::a"})
    nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op)
    op.tried.clear()
    assert nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op).addr == "13.37.0.65"
    assert [a for a, _ in op.tried] == ["13.37.0.65"]
    op.dead, op.refused = set(), {"13.37.0.65"}               # IPv4 refuses now (not slow): IPv6 is tried and answers
    assert nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op).addr == "2600::a"
    assert nf._SLOW_FAMILIES == set()


def test_a_refused_connection_doesnt_mark_the_family_slow(nf):
    op = Opener(refused={"2600::a"})
    nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op)
    assert nf._SLOW_FAMILIES == set()


def test_a_shorter_timeout_bounds_each_try_and_none_means_blocking_afterwards(nf):
    op = Opener()
    assert nf.connect(("h", 443), 3, resolve=resolver(V4C), open_socket=op) and op.tried == [("13.37.0.65", 3)]
    op.tried.clear()
    s = nf.connect(("h", 443), None, resolve=resolver(V4C), open_socket=op)
    assert op.tried == [("13.37.0.65", nf.CONNECT_S)] and s.timeout is None


def test_every_address_failing_raises_the_last_error_or_all_of_them(nf):
    op = Opener(dead={"2600::a"}, refused={"13.37.0.65"})
    with pytest.raises(ConnectionRefusedError):
        nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op)
    if sys.version_info >= (3, 11):
        with pytest.raises(ExceptionGroup):  # noqa: F821
            nf.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op, all_errors=True)


def test_a_dead_family_is_shared_with_the_next_process_for_ten_minutes(tmp_path):
    state = tmp_path / "state.json"
    first = load(state)
    first.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=Opener(dead={"2600::a"}))
    second = load(state)
    second.load_state()
    op = Opener()
    assert second.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=op).addr == "13.37.0.65"
    old = load(state)
    import json
    state.write_text(json.dumps({str(int(socket.AF_INET6)): 0}))      # long ago: forgotten
    old.load_state()
    assert old._SLOW_FAMILIES == set()


def test_an_unreadable_state_is_no_state(tmp_path):
    state = tmp_path / "state.json"
    state.write_text("not json")
    mod = load(state)
    mod.load_state()
    assert mod._SLOW_FAMILIES == set()
    mod.STATE_FILE = str(tmp_path / "missing-dir" / "x" / "s.json")
    mod.connect(("h", 443), 60, resolve=resolver(V6A, V4C), open_socket=Opener(dead={"2600::a"}))   # writes, no raise


def test_getaddrinfo_order_is_given_to_other_callers(nf):
    nf._SLOW_FAMILIES.add(socket.AF_INET6)
    assert [i[0] for i in nf.order([V6A, V6B, V4C])][0] == socket.AF_INET


def test_install_can_be_switched_off(nf, monkeypatch):
    before = socket.create_connection
    monkeypatch.setenv("AI_SERVE_NETFIX", "0")
    assert nf.install() is False and socket.create_connection is before


def test_a_real_process_gets_it_and_still_loads_the_next_sitecustomize(tmp_path):
    """The folder on PYTHONPATH, as a plugin's run.sh sets it: create_connection is the bounded one, a real HTTP request
    over loopback works, and a later sitecustomize on sys.path (a distribution's own) still runs."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("import builtins\nbuiltins.NEXT_SITECUSTOMIZE_RAN = True\n")
    code = ("import socket, urllib.request, builtins\n"
            "print(socket.create_connection.__module__)\n"
            f"print(urllib.request.urlopen('http://127.0.0.1:{httpd.server_address[1]}/', timeout=5).read().decode())\n"
            "print(getattr(builtins, 'NEXT_SITECUSTOMIZE_RAN', False))\n")
    env = {**os.environ, "PYTHONPATH": f"{FILE.parent}{os.pathsep}{other}",
           "AI_SERVE_NETFIX_STATE": str(tmp_path / "state.json")}
    env.pop("AI_SERVE_NETFIX", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    httpd.shutdown()
    assert out.stdout.split() == ["sitecustomize", "ok", "True"], out.stderr


# --- urllib3 (requests, faster-whisper's model check) connects with its own create_connection, not socket's:
# 2026-12-09 that one still waited on every dead IPv6 address of huggingface.co in turn ---

def test_urllib3s_connect_is_bounded_too_and_keeps_its_socket_options(nf, monkeypatch):
    tried = []

    def fake_open(info, timeout, source, socket_options=None):
        tried.append((info[4][0], timeout, socket_options))
        if info[0] == socket.AF_INET6:
            raise TimeoutError("timed out")
        return Sock(info[4][0])
    monkeypatch.setattr(nf, "_open_socket", fake_open)
    monkeypatch.setattr(nf, "_ORIGINAL_GETADDRINFO", resolver(V6A, V6B, V4C))
    opts = [(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
    s = nf.urllib3_create_connection(("[huggingface.co]", 443), 10.0, None, opts)
    assert s.addr == "13.37.0.65"
    assert tried == [("2600::a", nf.CONNECT_S, opts), ("13.37.0.65", nf.CONNECT_S, opts)]


def test_a_librarys_own_default_sentinel_means_the_socket_default_afterwards(nf, monkeypatch):
    class Token:                     # like urllib3's _TYPE_DEFAULT.token
        pass
    s = nf.connect(("h", 443), Token(), resolve=resolver(V4C), open_socket=Opener())
    assert s.timeout == socket.getdefaulttimeout()


def test_urllib3_imported_later_in_a_real_process_is_patched(tmp_path):
    fake = tmp_path / "fake"
    (fake / "urllib3" / "util").mkdir(parents=True)
    (fake / "urllib3" / "__init__.py").write_text("")
    (fake / "urllib3" / "util" / "__init__.py").write_text("")
    (fake / "urllib3" / "util" / "connection.py").write_text(
        "def create_connection(address, timeout=None, source_address=None, socket_options=None):\n    return 'own'\n")
    code = "from urllib3.util import connection\nprint(connection.create_connection.__name__)\n"
    env = {**os.environ, "PYTHONPATH": f"{FILE.parent}{os.pathsep}{fake}",
           "AI_SERVE_NETFIX_STATE": str(tmp_path / "state.json")}
    env.pop("AI_SERVE_NETFIX", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "urllib3_create_connection", out.stderr
