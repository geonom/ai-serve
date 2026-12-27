"""Whose user account opened a loopback connection -- a copy of ai-serve's backend/access/localuser.py (keep in step;
its tests there: tests/unit/test_local_user.py). Linux reads /proc/net/tcp{,6}, macOS sysctl net.inet.tcp.pcblist_n,
both without root; elsewhere, or when the table can't be read, the answer is unknown (None)."""
from __future__ import annotations

import os
import struct
import sys
from typing import Iterable, Optional, Tuple

_ESTABLISHED = "01"


def uid_from_proc(tables: Iterable[str], client_port: int, server_port: int) -> Optional[int]:
    """The uid of the established socket local=:client_port, remote=:server_port in /proc/net/tcp{,6} texts."""
    for text in tables:
        for line in text.splitlines()[1:]:
            f = line.split()
            if len(f) < 8 or ":" not in f[1] or ":" not in f[2]:
                continue
            try:
                local_port = int(f[1].rsplit(":", 1)[1], 16)
                remote_port = int(f[2].rsplit(":", 1)[1], 16)
                if local_port == client_port and remote_port == server_port and f[3] == _ESTABLISHED:
                    return int(f[7])
            except ValueError:
                continue
    return None


XSO_SOCKET, XSO_INPCB = 0x1, 0x10        # <netinet/in_pcb.h>, <sys/socketvar.h>


def uid_from_pcblist(data: bytes, client_port: int, server_port: int) -> Optional[int]:
    """The uid of the socket local=:client_port, remote=:server_port in a pcblist_n table: a header (its length in its
    first u32), then per connection items {u32 len, u32 kind} each padded to 8 bytes, starting with XSO_INPCB
    (foreign port at +16, local port at +18, network order); its XSO_SOCKET item holds so_uid at +64
    (struct xsocket_n, 4-byte packed). Anything that doesn't parse: None."""
    if len(data) < 8:
        return None
    off = (struct.unpack_from("<I", data, 0)[0] + 7) & ~7
    current = None
    while 8 <= off + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, off)
        if length < 8 or off + length > len(data):
            return None
        if kind == XSO_INPCB and length >= 20:
            current = struct.unpack_from(">HH", data, off + 16)          # (foreign, local)
        elif kind == XSO_SOCKET and length >= 68 and current == (server_port, client_port):
            return struct.unpack_from("<I", data, off + 64)[0]
        off += (length + 7) & ~7
    return None


def _pcblist_n() -> Optional[bytes]:
    """sysctl net.inet.tcp.pcblist_n (macOS); None when it can't be read."""
    try:
        import ctypes
        import ctypes.util
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        for _ in range(3):                         # the table may grow between asking its size and reading it
            size = ctypes.c_size_t(0)
            if libc.sysctlbyname(b"net.inet.tcp.pcblist_n", None, ctypes.byref(size), None, 0) != 0:
                return None
            buf = ctypes.create_string_buffer(size.value + 65536)
            size = ctypes.c_size_t(len(buf))
            if libc.sysctlbyname(b"net.inet.tcp.pcblist_n", buf, ctypes.byref(size), None, 0) == 0:
                return buf.raw[:size.value]
    except (OSError, AttributeError, TypeError):
        return None
    return None


def classify(uid: Optional[int], own_uid: int) -> Optional[str]:
    if uid is None:
        return None
    if uid == own_uid:
        return "self"
    return "root" if uid == 0 else "other"


def _account_name(uid: int) -> Optional[str]:
    try:
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError, OverflowError):
        return None


def _uid(client_port: int, server_port: int) -> Optional[int]:
    if sys.platform == "darwin":
        data = _pcblist_n()
        return uid_from_pcblist(data, client_port, server_port) if data else None
    if not sys.platform.startswith("linux"):
        return None
    tables = []
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(name, encoding="ascii", errors="replace") as f:
                tables.append(f.read())
        except OSError:
            continue
    return uid_from_proc(tables, client_port, server_port)


def who(client_port: int, server_port: int) -> Tuple[Optional[str], Optional[str]]:
    """(local_user, the account's name): the policy lets in "other" accounts the owner named (AI_SERVE_LOCAL_ACCOUNTS,
    owner 2026-12-22)."""
    uid = _uid(client_port, server_port)
    return classify(uid, os.getuid()), (_account_name(uid) if uid is not None else None)


def local_user(client_port: int, server_port: int) -> Optional[str]:
    """"self" | "root" | "other" | None (not found, or neither Linux nor macOS)."""
    return who(client_port, server_port)[0]
