"""The access middleware asks whose account opened a loopback connection and hands it to the policy (security
review 2026-12-09). A stand-in lookup here; the real one is tests/unit/test_local_user.py."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.access.middleware import AccessMiddleware
from backend.access.policy import AccessPolicy, ApiKey

KEY = "k" * 40


def client(who, seen):
    app = FastAPI()

    @app.get("/api/status")
    def status():
        return {"ok": True}

    def lookup(client_port, server_port):
        seen.append((client_port, server_port))
        return who
    app.add_middleware(AccessMiddleware, policy=AccessPolicy(api_key=ApiKey(KEY)), owner=lambda: None,
                       whois=lambda ip: None, local_user=lookup)
    return TestClient(app, client=("127.0.0.1", 50001))


def test_another_account_on_loopback_is_refused_and_the_lookup_gets_both_ports():
    seen = []
    r = client("other", seen).get("/api/status")
    assert r.status_code == 403 and "another user account" in r.json()["detail"]
    assert seen and seen[0][0] == 50001


def test_the_owners_account_passes_and_the_key_still_works_for_another():
    assert client("self", []).get("/api/status").status_code == 200
    assert client("other", []).get("/api/status", headers={"x-api-key": KEY}).status_code == 200


def test_a_lookup_that_fails_changes_nothing():
    def broken(*a):
        raise OSError("no /proc")
    app = FastAPI()
    app.get("/api/status")(lambda: {"ok": True})
    app.add_middleware(AccessMiddleware, policy=AccessPolicy(api_key=ApiKey(KEY)), owner=lambda: None,
                       whois=lambda ip: None, local_user=broken)
    assert TestClient(app, client=("127.0.0.1", 50002)).get("/api/status").status_code == 200


def test_a_lookup_naming_the_account_lets_a_trusted_one_in():
    """Owner 2026-12-22: the lookup may answer (kind, account); a named account in local_accounts is this machine."""
    def make(trusted):
        app = FastAPI()
        app.get("/api/status")(lambda: {"ok": True})
        app.add_middleware(AccessMiddleware, policy=AccessPolicy(api_key=ApiKey(KEY), local_accounts=trusted),
                           owner=lambda: None, whois=lambda ip: None, local_user=lambda c, s: ("other", "friend"))
        return TestClient(app, client=("127.0.0.1", 50003))
    assert make(("friend",)).get("/api/status").status_code == 200
    assert make(()).get("/api/status").status_code == 403

