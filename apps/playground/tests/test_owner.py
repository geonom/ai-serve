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
