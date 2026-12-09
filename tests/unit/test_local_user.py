"""Whose account opened a loopback connection (backend/access/localuser.py), for the access policy's local_user
(security review 2026-12-09: another account on a shared computer must not count as the owner). Linux reads
/proc/net/tcp{,6}; elsewhere it is unknown (None) for now -- the policy then behaves as before."""
import os
import socket
import struct
import sys

import pytest

from backend.access import localuser as L

# a client socket 127.0.0.1:51234 -> 127.0.0.1:8030 of uid 1001, the server's side (uid 1000), a listening socket,
# and an IPv6 one (::1 port 51300 -> 8030) of uid 0
TCP = """  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:1F5E 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 11 1 0 100 0 0 10 0
   1: 0100007F:C822 0100007F:1F5E 01 00000000:00000000 00:00000000 00000000  1001        0 12 1 0 20 4 30 10 -1
   2: 0100007F:1F5E 0100007F:C822 01 00000000:00000000 00:00000000 00000000  1000        0 13 1 0 20 4 30 10 -1
"""
TCP6 = """  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 00000000000000000000000001000000:C864 00000000000000000000000001000000:1F5E 01 00000000:00000000 00:00000000 00000000     0        0 14 1 0 20 4 30 10 -1
"""


def test_the_client_side_of_the_connection_names_its_uid():
    assert L.uid_from_proc([TCP, TCP6], client_port=0xC822, server_port=8030) == 1001
    assert L.uid_from_proc([TCP, TCP6], client_port=0xC864, server_port=8030) == 0


def test_no_such_connection_is_none():
    assert L.uid_from_proc([TCP, TCP6], client_port=4242, server_port=8030) is None
    assert L.uid_from_proc(["garbage", ""], client_port=0xC822, server_port=8030) is None


@pytest.mark.parametrize("uid,expected", [(1000, "self"), (0, "root"), (1001, "other"), (None, None)])
def test_classify(uid, expected):
    assert L.classify(uid, own_uid=1000) == expected


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/net/tcp")
def test_a_real_loopback_connection_is_this_account():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    cli = socket.create_connection(srv.getsockname())
    conn, _ = srv.accept()
    try:
        client_port, server_port = cli.getsockname()[1], srv.getsockname()[1]
        assert L.local_user(client_port, server_port) == "self"
    finally:
        for s in (cli, conn, srv):
            s.close()


# --- macOS: sysctl net.inet.tcp.pcblist_n, readable without root and holding every socket's uid. Its layout as
# measured on the owner's Mac (macOS 26.7.3, 2026-12-09, a test connection as uid 503 and one as nobody): a 24-byte
# header, then per connection items {u32 len, u32 kind} padded to 8 bytes -- XSO_INPCB (0x10, 104 bytes: foreign
# port at +16, local port at +18, big-endian), XSO_SOCKET (0x1, 104 bytes: so_uid at +64), then receive/send buffer
# (0x2, 0x4: 32), stats (0x8: 136), tcpcb (0x20: 204).

def _item(kind, length, fill=None):
    b = bytearray(length)
    struct.pack_into("<II", b, 0, length, kind)
    for off, fmt, value in fill or ():
        struct.pack_into(fmt, b, off, value)
    return bytes(b) + bytes((-length) % 8)


def _conn(fport, lport, uid):
    return (_item(0x10, 104, [(16, ">H", fport), (18, ">H", lport)]) + _item(0x1, 104, [(64, "<I", uid)])
            + _item(0x2, 32) + _item(0x4, 32) + _item(0x8, 136) + _item(0x20, 204))


def _pcblist(*conns):
    header = bytearray(24)
    struct.pack_into("<I", header, 0, 24)
    return bytes(header) + b"".join(_conn(*c) for c in conns) + bytes(header)


# as on the Mac: server 49385; nobody's client 49387, the owner's client 49386; each with its server-side socket
MAC = _pcblist((49387, 49385, 503), (49385, 49387, 4294967294), (49386, 49385, 503), (49385, 49386, 503), (0, 49385, 503))


def test_mac_the_client_socket_names_its_uid():
    assert L.uid_from_pcblist(MAC, client_port=49387, server_port=49385) == 4294967294
    assert L.uid_from_pcblist(MAC, client_port=49386, server_port=49385) == 503
    assert L.uid_from_pcblist(MAC, client_port=40000, server_port=49385) is None


@pytest.mark.parametrize("data", [b"", b"\x18\0\0\0", MAC[:700], bytes(64), b"\xff" * 300])
def test_mac_a_short_or_broken_table_is_none(data):
    assert L.uid_from_pcblist(data, client_port=49387, server_port=49385) is None


def test_mac_dispatch_reads_the_table_and_classifies(monkeypatch):
    monkeypatch.setattr(L.sys, "platform", "darwin")
    monkeypatch.setattr(L, "_pcblist_n", lambda: MAC)
    monkeypatch.setattr(L.os, "getuid", lambda: 503)
    assert L.local_user(49387, 49385) == "other" and L.local_user(49386, 49385) == "self"
    monkeypatch.setattr(L, "_pcblist_n", lambda: None)              # sysctl unavailable: unknown, as before
    assert L.local_user(49387, 49385) is None


def test_elsewhere_it_is_unknown(monkeypatch):
    monkeypatch.setattr(L.sys, "platform", "win32")
    assert L.local_user(51234, 8030) is None
