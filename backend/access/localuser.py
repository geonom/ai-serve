"""Whose user account opened a loopback connection -- the access policy's `local_user` (security review 2026-12-09: on a
shared computer another account reaching 127.0.0.1 must not count as the owner).

Linux: the kernel's sock_diag over netlink finds the connection's socket by its address, with its uid -- since
2026-12-24, as /proc/net/tcp also lists every TIME_WAIT socket (~3700 here, 10 ms to read per new connection, in the
thread pool every other blocking call shares). Fallback: /proc/net/tcp and /proc/net/tcp6 list every TCP socket of
this network namespace with its uid, also other users' (readable without root). macOS: sysctl net.inet.tcp.pcblist_n
(what netstat reads) does the same, also without root -- its layout measured on the owner's Mac (macOS 26.7.3,
2026-12-09; see uid_from_pcblist). The client's socket is the one whose local port is the client's port and whose
remote port is the gateway's. Elsewhere, or when the table can't be read, the answer is None -- the policy then
behaves as before.
Tests: tests/unit/test_local_user.py."""
from __future__ import annotations

import os
import socket
import struct
import sys
from typing import Iterable, Optional, Tuple

_ESTABLISHED = "01"


def uid_from_proc(tables: Iterable[str], client_port: int, server_port: int) -> Optional[int]:
    """The uid of the established socket local=:client_port, remote=:server_port in /proc/net/tcp{,6} texts.
    Only lines naming the client port are split (2026-12-24: ~4000 sockets during a flood of new connections, 14 ms
    per lookup when every line was parsed)."""
    needle = f":{client_port:04X} "
    for text in tables:
        at = text.find(needle)
        while at >= 0:
            start = text.rfind("\n", 0, at) + 1
            end = text.find("\n", at)
            line = text[start:end if end >= 0 else len(text)]
            at = text.find(needle, end if end >= 0 else len(text))
            f = line.split()
            if len(f) < 8 or ":" not in f[1] or ":" not in f[2] or f[0] == "sl":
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


_SOCK_DIAG_BY_FAMILY, _NLMSG_DONE, _NLMSG_ERROR = 20, 3, 2
_NETLINK_SOCK_DIAG = 4
_TCP_ESTABLISHED = 1


def uid_from_diag(data: bytes, client_port: int, server_port: int) -> Optional[int]:
    """The uid of the established socket sport=client_port, dport=server_port in sock_diag answers (netlink messages:
    nlmsghdr, then inet_diag_msg -- family, state, timer, retrans, sockid with big-endian ports, expires, rqueue,
    wqueue, uid, inode)."""
    at = 0
    while at + 16 <= len(data):
        length, kind = struct.unpack_from("=IH", data, at)
        if length < 16 or at + length > len(data):
            return None
        if kind == _SOCK_DIAG_BY_FAMILY and length >= 16 + 72:
            body = at + 16
            state = data[body + 1]
            sport, dport = struct.unpack_from(">HH", data, body + 4)
            if state == _TCP_ESTABLISHED and sport == client_port and dport == server_port:
                return struct.unpack_from("=I", data, body + 64)[0]
        at += (length + 3) & ~3
    return None


_LOOPBACK_PAIRS = ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"), (socket.AF_INET6, "::ffff:127.0.0.1"))


def _diag_exact(family: int, host: str, client_port: int, server_port: int) -> Optional[int]:
    """One socket by its full address (client host:port -> server host:port), looked up by the kernel in its hash
    table: ~0.01 ms, whatever the number of sockets. None: no such socket, or netlink refused."""
    addr = socket.inet_pton(family, host).ljust(16, b"\0")
    sockid = struct.pack(">HH", client_port, server_port) + addr + addr + struct.pack("=III", 0, 0xFFFFFFFF, 0xFFFFFFFF)
    req = struct.pack("=BBBBI", family, socket.IPPROTO_TCP, 0, 0, 0xFFFFFFFF) + sockid
    try:
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, _NETLINK_SOCK_DIAG) as s:
            s.settimeout(1.0)
            s.send(struct.pack("=IHHII", 16 + len(req), _SOCK_DIAG_BY_FAMILY, 0x1, 1, 0) + req)
            return uid_from_diag(s.recv(65536), client_port, server_port)
    except (OSError, ValueError, struct.error):
        return None


def _uid_netlink(client_port: int, server_port: int) -> Optional[int]:
    """The loopback connection's uid by exact lookups (IPv4, IPv6, IPv4 mapped into IPv6); None when none matches."""
    for family, host in _LOOPBACK_PAIRS:
        uid = _diag_exact(family, host, client_port, server_port)
        if uid is not None:
            return uid
    return None


def _uid(client_port: int, server_port: int) -> Optional[int]:
    if sys.platform == "darwin":
        data = _pcblist_n()
        return uid_from_pcblist(data, client_port, server_port) if data else None
    if not sys.platform.startswith("linux"):
        return None
    uid = _uid_netlink(client_port, server_port)
    if uid is not None:
        return uid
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
