"""Whose user account opened a loopback connection -- the access policy's `local_user` (security review 2026-12-09:
on a shared computer another account reaching 127.0.0.1 must not count as the owner).

Linux: /proc/net/tcp and /proc/net/tcp6 list every TCP socket of this network namespace with its uid, also other
users' (readable without root). macOS: sysctl net.inet.tcp.pcblist_n (what netstat reads) does the same, also
without root -- its layout measured on the owner's Mac (macOS 26.7.3, 2026-12-09; see uid_from_pcblist). The
client's socket is the one whose local port is the client's port and whose remote port is the gateway's. Elsewhere,
or when the table can't be read, the answer is None -- the policy then behaves as before.
Tests: tests/unit/test_local_user.py."""
from __future__ import annotations

import os
import struct
import sys
from typing import Iterable, Optional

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


def local_user(client_port: int, server_port: int) -> Optional[str]:
    """"self" | "root" | "other" | None (not found, or neither Linux nor macOS)."""
    if sys.platform == "darwin":
        data = _pcblist_n()
        return classify(uid_from_pcblist(data, client_port, server_port), os.getuid()) if data else None
    if not sys.platform.startswith("linux"):
        return None
    tables = []
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(name, encoding="ascii", errors="replace") as f:
                tables.append(f.read())
        except OSError:
            continue
    return classify(uid_from_proc(tables, client_port, server_port), os.getuid())
