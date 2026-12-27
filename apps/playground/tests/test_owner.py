"""Only the owner uses the Playground (playground/owner.py): at this machine or via Tailscale Serve with the owner's
login -- never another tailnet user, never the internet, never a foreign page, never someone a sign-in proxy vouches
for."""
import pytest

from playground.owner import Unauthenticated, identify


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN", "me@example.org")
    monkeypatch.setenv("LLAMA_SERVE_OWNER_SUB", "owner-id")
    monkeypatch.setenv("LLAMA_SERVE_LOCAL_HOSTS", "my-pc,my-pc.tail0.ts.net")


def test_at_this_machine_is_the_owner():
    p = identify({"Host": "localhost:8037"}, "127.0.0.1")
    assert (p.sub, p.via, p.is_owner) == ("owner-id", "local", True)
    assert identify({"Host": "127.0.0.1:8037"}, "::1").is_owner
    assert identify({"Host": "my-pc:8037", "Origin": "http://my-pc:8037"}, "::ffff:127.0.0.1").is_owner


def test_owner_via_tailscale_serve():
    p = identify({"Host": "my-pc.tail0.ts.net", "Tailscale-User-Login": "me@example.org"}, "127.0.0.1")
    assert (p.via, p.is_owner) == ("tailscale", True)


@pytest.mark.parametrize("headers,peer", [
    ({"Host": "localhost"}, "100.64.0.7"),                                          # not loopback
    ({"Host": "localhost"}, ""),
    ({"Host": "localhost", "Tailscale-User-Login": "someone@example.org"}, "127.0.0.1"),   # another tailnet user
    ({"Host": "localhost", "Tailscale-Funnel-Request": "?1"}, "127.0.0.1"),          # the internet
    ({"Host": "evil.example.org"}, "127.0.0.1"),                                     # DNS rebinding
    ({"Host": "localhost", "Origin": "https://evil.example.org"}, "127.0.0.1"),      # a foreign page
    ({"Host": "localhost", "Origin": "null"}, "127.0.0.1"),
    ({"Host": "localhost", "X-Some-Proxy-Identity": "eyJ..."}, "127.0.0.1"),         # vouched for by a proxy in front
    ({"Host": "localhost", "x-sso-jwt-assertion": "eyJ..."}, "127.0.0.1"),
])
def test_nobody_else(headers, peer):
    with pytest.raises(Unauthenticated):
        identify(headers, peer)


def test_tailscale_without_a_configured_owner_login_is_nobody(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVE_OWNER_TAILSCALE_LOGIN")
    with pytest.raises(Unauthenticated):
        identify({"Host": "localhost", "Tailscale-User-Login": "me@example.org"}, "127.0.0.1")


def test_owner_id_defaults(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVE_OWNER_SUB")
    assert identify({"Host": "localhost"}, "127.0.0.1").sub == "owner"


# --- other user accounts on this machine (owner 2026-12-22: "Alle auch lokalen Nutzer sollten eigene Bereiche in
# allen Apps haben") -- with the request's ports (connection) the account that opened the connection decides: the
# Playground's own account (and root, unknown) is the owner, an account named in AI_SERVE_LOCAL_ACCOUNTS is the
# person "local:<name>" with their own gallery and comparisons, any other account is nobody.

def _ask(found, trusted="friend", monkeypatch=None):
    monkeypatch.setenv("AI_SERVE_LOCAL_ACCOUNTS", trusted)
    return identify({"Host": "localhost:8037"}, "127.0.0.1", connection=(51234, 8037),
                    account_lookup=lambda c, s: found)


@pytest.mark.parametrize("found", [("self", "alex"), ("root", "root"), (None, None)])
def test_the_playgrounds_own_account_root_and_unknown_are_the_owner(found, monkeypatch):
    assert _ask(found, monkeypatch=monkeypatch).is_owner


def test_a_named_account_is_its_own_person(monkeypatch):
    p = _ask(("other", "friend"), monkeypatch=monkeypatch)
    assert (p.sub, p.name, p.via, p.is_owner) == ("local:friend", "friend", "local-account", False)


@pytest.mark.parametrize("found,trusted", [(("other", "mallory"), "friend"), (("other", None), "friend"),
                                           (("other", "friend"), "")])
def test_any_other_account_is_nobody(found, trusted, monkeypatch):
    with pytest.raises(Unauthenticated, match="AI_SERVE_LOCAL_ACCOUNTS"):
        _ask(found, trusted, monkeypatch=monkeypatch)


def test_the_server_asks_whose_account_opened_the_connection(tmp_path, monkeypatch):
    """The real server hands the request's ports to identify: here a stand-in lookup says "friend"."""
    import http.client
    import json
    import threading
    from playground import owner
    from playground.server import make_server
    seen = []
    monkeypatch.setenv("AI_SERVE_LOCAL_ACCOUNTS", "friend")
    monkeypatch.setattr(owner, "connection_account", lambda c, s: seen.append((c, s)) or ("other", "friend"))
    srv = make_server(0, "http://127.0.0.1:9", data_dir=str(tmp_path), identify=owner.identify)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
        c.request("GET", "/sw/me", headers={"Host": "localhost"})
        r = c.getresponse()
        assert r.status == 200 and json.loads(r.read()) == {"name": "friend", "is_owner": False, "at_home": False}
        assert seen and seen[0][1] == srv.server_address[1]
    finally:
        srv.shutdown()
