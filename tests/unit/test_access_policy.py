"""Who may use the dashboard and the local APIs (backend/access/policy.py).

Before (architecture review 2026-10-16): the backend listened on 0.0.0.0:8030 with no
key -- every device on the LAN or tailnet could load/stop models, start/stop
services and pause/cancel/DELETE training jobs.

Rules under test:
- Open paths: prefixes whose endpoints check a credential of their own pass here -- none by default; an
  installation's own additions may name some, and say whether a request from the internet may reach them.
- Requests marked as coming from the internet (Tailscale Funnel, Cloudflare Tunnel) get nothing else.
- This machine (loopback) is trusted -- unless the request came in through
  Tailscale Serve (identity header present), then only the owner.
- Tailnet peers: only devices of the machine's Tailscale owner (login via
  `tailscale whois`), not other users' shared-in devices.
- Everything else (LAN, ...) only with LLAMA_SERVE_API_KEY (Bearer, constant-time,
  >= 32 chars, else disabled). The key is an alternative credential, never an extra
  requirement for the owner's own devices."""
import pytest

from backend.access.policy import AccessPolicy, ApiKey, OpenPath, PeerKind, classify_peer

OWNER = "owner@github"
KEY = "k" * 40


OPEN = (OpenPath("/own-key/", from_internet=True), OpenPath("/own-token/"))


def policy(key=KEY, open_paths=()):
    return AccessPolicy(api_key=ApiKey(key), open_paths=open_paths)


def decide(peer, path="/api/status", headers=None, login=None, owner=OWNER, key=KEY, open_paths=()):
    return policy(key, open_paths).decide(peer=peer, path=path, headers=headers or {}, owner=owner, peer_login=login)


class TestClassify:
    @pytest.mark.parametrize("peer,kind", [
        ("127.0.0.1", PeerKind.LOOPBACK), ("::1", PeerKind.LOOPBACK),
        ("100.64.7.11", PeerKind.TAILNET), ("fd7a:115c:a1e0::7536:4a31", PeerKind.TAILNET),
        ("192.168.1.40", PeerKind.OTHER), ("203.0.113.7", PeerKind.OTHER),
        ("testclient", PeerKind.OTHER), (None, PeerKind.OTHER), ("", PeerKind.OTHER),
    ])
    def test_kinds(self, peer, kind):
        assert classify_peer(peer) == kind


class TestDecide:
    def test_loopback_allowed(self):
        assert decide("127.0.0.1").allowed

    def test_owner_tailnet_device_allowed(self):
        assert decide("100.64.7.11", login=OWNER).allowed
        assert decide("100.64.7.11", login="Owner@GitHub").allowed

    def test_other_tailnet_user_refused(self):
        d = decide("100.64.7.11", login="someone@example.com")
        assert not d.allowed and "owner" in d.reason

    def test_tailnet_without_identity_refused(self):
        assert not decide("100.64.7.11", login=None).allowed

    def test_owner_unknown_refuses_tailnet(self):
        assert not decide("100.64.7.11", login=OWNER, owner=None).allowed
        assert decide("127.0.0.1", owner=None).allowed

    def test_lan_refused_without_key(self):
        d = decide("192.168.1.40")
        assert not d.allowed and "key" in d.reason.lower()

    def test_lan_with_key(self):
        assert decide("192.168.1.40", headers={"authorization": f"Bearer {KEY}"}).allowed

    @pytest.mark.parametrize("auth", [f"Bearer {KEY[:-1]}", "Bearer ", KEY, f"Basic {KEY}", f"Bearer {KEY}x"])
    def test_wrong_key(self, auth):
        assert not decide("192.168.1.40", headers={"authorization": auth}).allowed

    def test_short_key_disables_key_access(self):
        assert not decide("192.168.1.40", headers={"authorization": "Bearer short"}, key="short").allowed
        assert not decide("192.168.1.40", headers={"authorization": "Bearer "}, key="").allowed

    @pytest.mark.parametrize("path", ["/", "/app.js", "/api/services", "/v1/chat/completions", "/docs",
                                      "/openapi.json", "/own-key/v1/models", "/own-token/jobs"])
    def test_everything_is_guarded_by_default(self, path):
        assert not decide("192.168.1.40", path=path).allowed

    def test_open_paths_pass(self):
        assert decide("203.0.113.7", path="/own-key/v1/models", open_paths=OPEN).allowed
        assert decide("192.168.1.40", path="/own-token/jobs", open_paths=OPEN).allowed

    @pytest.mark.parametrize("h", [{"tailscale-funnel-request": "?1"}, {"cf-connecting-ip": "1.2.3.4"}])
    def test_internet_requests_get_nothing_by_default(self, h):
        assert not decide("127.0.0.1", headers=h).allowed
        assert not decide("127.0.0.1", headers={**h, "authorization": f"Bearer {KEY}"}).allowed
        assert not decide("127.0.0.1", path="/own-key/v1/models", headers=h).allowed

    @pytest.mark.parametrize("h", [{"tailscale-funnel-request": "?1"}, {"cf-connecting-ip": "1.2.3.4"}])
    def test_internet_requests_reach_only_open_paths_meant_for_them(self, h):
        assert decide("127.0.0.1", path="/own-key/v1/models", headers=h, open_paths=OPEN).allowed
        assert not decide("127.0.0.1", path="/own-token/jobs", headers=h, open_paths=OPEN).allowed
        assert not decide("127.0.0.1", headers=h, open_paths=OPEN).allowed

    def test_via_tailscale_serve_only_owner(self):
        # Serve proxies from loopback and sets the peer's identity (stripping
        # client-supplied copies)
        assert decide("127.0.0.1", headers={"tailscale-user-login": OWNER}).allowed
        assert not decide("127.0.0.1", headers={"tailscale-user-login": "x@y"}).allowed

    @pytest.mark.parametrize("path", ["/own-key", "/own-keyx", "/own-key/../api/status", "/own-key/%2e%2e/api",
                                      "/own-key\\..\\api", "/own-tokenx/jobs", "/own-key/./v1"])
    def test_prefix_tricks(self, path):
        assert not decide("192.168.1.40", path=path, open_paths=OPEN).allowed


class TestApiKey:
    def test_matches(self):
        assert ApiKey(KEY).matches(f"Bearer {KEY}")
        assert not ApiKey(KEY).matches(None)

    def test_disabled(self):
        assert not ApiKey("").enabled and not ApiKey("x" * 31).enabled and ApiKey(KEY).enabled


class TestAnthropicKeyHeader:
    """/v1/messages (2026-12-03): Anthropic's clients send the key as `x-api-key`, not as `Authorization: Bearer`.
    The same LLAMA_SERVE_API_KEY, in either header -- the exact key, nothing derived; never for tunnel requests;
    a disabled key matches nothing."""

    def test_the_key_in_x_api_key_is_accepted_from_the_lan(self):
        d = decide("192.168.1.40", path="/v1/messages", headers={"x-api-key": KEY})
        assert d.allowed and d.reason == "API key"

    @pytest.mark.parametrize("value", ["", "wrong" * 8, f"Bearer {KEY}", KEY + "x", KEY[:-1], f" {KEY}"])
    def test_anything_but_the_exact_key_is_refused(self, value):
        assert not decide("192.168.1.40", path="/v1/messages", headers={"x-api-key": value}).allowed

    def test_header_name_is_case_insensitive(self):
        assert decide("192.168.1.40", path="/v1/messages", headers={"X-Api-Key": KEY}).allowed

    def test_a_disabled_key_matches_no_header(self):
        p = policy(key="")
        for h in ({"x-api-key": ""}, {"x-api-key": "None"}, {"authorization": "Bearer "}):
            assert not p.decide(peer="192.168.1.40", path="/v1/messages", headers=h, owner=OWNER,
                                peer_login=None).allowed

    def test_tunnel_requests_get_nothing_even_with_the_key(self):
        h = {"x-api-key": KEY, "Tailscale-Funnel-Request": "?1"}
        assert not decide("127.0.0.1", path="/v1/messages", headers=h).allowed

    def test_api_key_unit(self):
        assert ApiKey(KEY).matches_any({"x-api-key": KEY})
        assert ApiKey(KEY).matches_any({"authorization": f"Bearer {KEY}"})
        assert not ApiKey(KEY).matches_any({})
        assert not ApiKey(None).matches_any({"x-api-key": "None"})


class TestDnsRebindingAndCrossSite:
    """Found 2026-10-23 while building Novel-App's MCP endpoint: this machine and the owner's devices need no
    credential, so a web page could act as them –
    - DNS rebinding: evil.example re-points its name at 127.0.0.1 (or this machine's tailnet IP). The browser treats
      the requests as same-origin: GETs then carry no Origin, only Host = evil.example – it could read logs and
      lists, and change things.
    - Cross-site requests: any page can POST a form to http://localhost:8030/api/… – Host is fine, Origin is not.
    Rules: requests trusted for where they come from (loopback, the owner's tailnet devices) must name this machine
    in Host (an IP address, localhost, this machine's names) and, if they carry an Origin, come from this machine
    (its names or its own addresses). Credential holders (an open path's own credential, the API key) are not affected: a page
    can't forge those."""
    NAMES = frozenset({"localhost", "my-pc", "my-pc.example-tailnet.ts.net"})
    OWN_IPS = frozenset({"127.0.0.1", "::1", "100.101.102.103", "192.168.1.40"})

    def hosted(self, peer, headers, path="/api/status", login=OWNER):
        p = AccessPolicy(api_key=ApiKey(KEY), known_hosts=lambda: (self.NAMES, self.OWN_IPS))
        return p.decide(peer=peer, path=path, headers=headers, owner=OWNER, peer_login=login)

    @pytest.mark.parametrize("host", ["localhost:8030", "127.0.0.1:8030", "[::1]:8030", "my-pc:8030",
                                      "my-pc.example-tailnet.ts.net".upper(), "100.101.102.103:8030", "10.0.0.7:8030"])
    def test_this_machines_names_and_any_ip_are_fine_as_host(self, host):
        assert self.hosted("127.0.0.1", {"host": host}).allowed

    def test_a_rebinding_host_is_refused_also_for_the_owners_tailnet_device(self):
        for peer in ("127.0.0.1", "100.64.0.9"):
            d = self.hosted(peer, {"host": "evil.example:8030"})
            assert not d.allowed and "host" in d.reason.lower()

    @pytest.mark.parametrize("origin", ["https://evil.example", "http://192.168.1.50:8000", "null",
                                        "http://localhost.evil.example"])
    def test_a_foreign_origin_is_refused(self, origin):
        d = self.hosted("127.0.0.1", {"host": "localhost:8030", "origin": origin})
        assert not d.allowed and "origin" in d.reason.lower()

    @pytest.mark.parametrize("origin", ["http://localhost:8030", "http://127.0.0.1:5173", "http://100.101.102.103:8030",
                                        "https://my-pc.example-tailnet.ts.net:18030", "http://[::1]:8030"])
    def test_this_machines_own_pages_are_fine_as_origin(self, origin):
        assert self.hosted("127.0.0.1", {"host": "localhost:8030", "origin": origin}).allowed

    def test_credentials_are_not_affected(self):
        evil = {"host": "evil.example", "origin": "https://evil.example"}
        assert self.hosted("8.8.8.8", {**evil, "authorization": f"Bearer {KEY}"}).allowed
        p = AccessPolicy(api_key=ApiKey(KEY), known_hosts=lambda: (self.NAMES, self.OWN_IPS), open_paths=OPEN)
        assert p.decide(peer="127.0.0.1", path="/own-key/v1/models", headers=evil, owner=OWNER, peer_login=None).allowed

    def test_without_known_hosts_nothing_changes(self):
        """The check is switched on by passing known_hosts (main.py does); other uses of the policy keep working."""
        assert decide("127.0.0.1", headers={"host": "evil.example"}).allowed


class TestForeignPagesCantActAsTheOwner:
    """Security review 2026-12-09:
    - `GET /terminate` stopped the gateway from any web page: `<img src="http://localhost:8030/terminate">` carries
      no Origin, Host is localhost, so it counted as "this machine". Browsers do mark such requests
      `Sec-Fetch-Site: cross-site` -- refused now for everyone without a credential.
    - The Origin check accepts any port of this machine (an app's own page, a Vite dev server on 5173 -- on purpose),
      so a page of any local app (ComfyUI on 8188, an app with an XSS) could install a plugin and confirm its
      setup.sh. Owner actions (installing, starting/stopping, exposure, downloads, devices, /terminate) now take an
      Origin only when it is the gateway itself (same scheme, host and port as Host): the dashboard. Requests
      without an Origin (curl, the CLI, an app's server) are unaffected."""
    NAMES = frozenset({"localhost", "my-pc", "my-pc.example-tailnet.ts.net"})
    OWN_IPS = frozenset({"127.0.0.1", "::1", "100.101.102.103"})

    def ask(self, headers, path="/api/status", peer="127.0.0.1", login=OWNER):
        p = AccessPolicy(api_key=ApiKey(KEY), known_hosts=lambda: (self.NAMES, self.OWN_IPS))
        return p.decide(peer=peer, path=path, headers=headers, owner=OWNER, peer_login=login)

    def test_a_cross_site_request_without_origin_is_refused(self):
        d = self.ask({"host": "localhost:8030", "sec-fetch-site": "cross-site"}, path="/terminate")
        assert not d.allowed and "site" in d.reason.lower()

    @pytest.mark.parametrize("site", ["same-origin", "same-site", "none"])
    def test_same_site_and_typed_addresses_are_fine(self, site):
        assert self.ask({"host": "localhost:8030", "sec-fetch-site": site}).allowed

    def test_a_cross_site_request_with_the_api_key_is_fine(self):
        assert self.ask({"host": "localhost:8030", "sec-fetch-site": "cross-site", "x-api-key": KEY},
                        peer="8.8.8.8").allowed

    @pytest.mark.parametrize("path", ["/terminate", "/api/plugins/add", "/api/plugins/add/job1/confirm",
                                      "/api/plugins/comfyui/install", "/api/plugins/comfyui/start",
                                      "/api/services/comfyui/start", "/api/services/x/exposure",
                                      "/api/model-servers", "/api/cluster/enroll", "/api/models/hf/download",
                                      "/api/start", "/api/stop", "/api/models/unload", "/api/gpu/consumers/x/unload",
                                      "/api/llamacpp/runtimes", "/api/llamacpp/install", "/api/llamacpp/default",
                                      "/api/llamacpp/pins", "/api/llamacpp/probe", "/api/llamacpp/runtimes/b1"])
    def test_owner_actions_refuse_another_local_page(self, path):
        for origin in ("http://localhost:8188", "http://127.0.0.1:5173", "https://my-pc.example-tailnet.ts.net:18080"):
            d = self.ask({"host": "localhost:8030", "origin": origin}, path=path)
            assert not d.allowed and "dashboard" in d.reason.lower(), (path, origin)

    @pytest.mark.parametrize("host,origin", [("localhost:8030", "http://localhost:8030"),
                                             ("LOCALHOST:8030", "http://localhost:8030"),
                                             ("my-pc.example-tailnet.ts.net", "https://my-pc.example-tailnet.ts.net"),
                                             ("my-pc.example-tailnet.ts.net:443", "https://my-pc.example-tailnet.ts.net"),
                                             ("100.101.102.103:8030", "http://100.101.102.103:8030")])
    def test_owner_actions_from_the_dashboard_itself_are_fine(self, host, origin):
        assert self.ask({"host": host, "origin": origin}, path="/api/plugins/add").allowed

    def test_owner_actions_without_origin_are_fine(self):
        assert self.ask({"host": "localhost:8030"}, path="/api/plugins/add/job1/confirm").allowed

    @pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/status", "/api/plugins", "/api/plugins/available",
                                      "/api/tts/generate", "/api/llamacpp"])
    def test_other_paths_still_take_this_machines_other_pages(self, path):
        assert self.ask({"host": "localhost:8030", "origin": "http://127.0.0.1:5173"}, path=path).allowed


class TestOtherUserAccountsOnThisMachine:
    """Security review 2026-12-09: everything reaching loopback was "this machine" -- also another user account on a
    shared computer (a family Mac, a lab PC), which could install a plugin and have its setup.sh run as the owner.
    The connection's owner (local_user, found by the adapter) decides: the owner's own account and root (tailscaled
    proxies Tailscale Serve) stay "this machine"; another account is treated like another network (the API key);
    unknown (it couldn't be found out) changes nothing."""

    def ask(self, local_user, headers=None, path="/api/plugins/add"):
        return policy().decide(peer="127.0.0.1", path=path, headers=headers or {}, owner=OWNER, peer_login=None,
                               local_user=local_user)

    @pytest.mark.parametrize("who", ["self", "root", None])
    def test_the_owners_account_root_and_unknown_are_this_machine(self, who):
        d = self.ask(who)
        assert d.allowed and d.reason == "this machine"

    def test_another_account_is_refused_without_the_key(self):
        d = self.ask("other")
        assert not d.allowed and "another user account" in d.reason

    def test_another_account_with_the_key_is_fine(self):
        d = self.ask("other", headers={"x-api-key": KEY})
        assert d.allowed and d.reason == "API key"

    def test_another_account_cant_pass_as_tailscale_serve(self):
        d = self.ask("other", headers={"tailscale-user-login": OWNER})
        assert not d.allowed

    def test_the_owner_at_home_rule_doesnt_see_another_account_as_home(self):
        from backend.plugins.install import refusal
        d = self.ask("other", headers={"x-api-key": KEY})
        assert refusal(d.reason, {}) is not None          # installing plugins: never with the key alone


class TestAccountsTheOwnerTrusts:
    """Owner 2026-12-22: a friend "darf auch zugreifen ... Dashboard und ssh, so wie ich auch" -- "und sie sollten auch
    starten können aber nicht installieren". Accounts on this machine the owner names (AI_SERVE_LOCAL_ACCOUNTS) get
    the dashboard and the APIs like the owner, also through an SSH tunnel, and may start and stop things; they don't
    install or download (plugins, models, llama.cpp versions, devices' runtimes and models) and don't change who may
    reach what (door shares, service exposure, the tools switched on for agents). Every other account still needs the
    key; the name only counts together with the "other" the lookup found."""

    def ask(self, local_user, account, trusted=("friend",), headers=None, path="/api/status", method="GET"):
        p = AccessPolicy(ApiKey(KEY), known_hosts=None, local_accounts=trusted)
        return p.decide(peer="127.0.0.1", path=path, headers=headers or {}, owner=OWNER, peer_login=None,
                        local_user=local_user, local_account=account, method=method)

    @pytest.mark.parametrize("method,path", [
        ("GET", "/"), ("GET", "/api/status"), ("POST", "/v1/chat/completions"), ("POST", "/api/start"),
        ("POST", "/api/stop"), ("POST", "/api/services/playground/start"), ("POST", "/api/services/playground/stop"),
        ("POST", "/api/models/unload"), ("POST", "/api/gpu/consumers/llm:8080/unload"), ("GET", "/api/plugins/add"),
        ("GET", "/api/llamacpp"), ("GET", "/api/tools/policy"), ("POST", "/api/plugins/image-serve/release")])
    def test_a_named_account_uses_and_starts_like_the_owner(self, method, path):
        d = self.ask("other", "friend", path=path, method=method)
        assert d.allowed and "friend" in d.reason

    @pytest.mark.parametrize("method,path", [
        ("POST", "/api/plugins/add"), ("POST", "/api/plugins/add/abc/confirm"), ("POST", "/api/plugins/x/install"),
        ("POST", "/api/models/hf/download"), ("POST", "/api/llamacpp/runtimes"), ("PUT", "/api/llamacpp/default"),
        ("POST", "/api/cluster/enrollments"), ("POST", "/api/cluster/nodes/mac/runtime"),
        ("POST", "/api/cluster/nodes/mac/models"), ("POST", "/api/cluster/models"),
        ("POST", "/api/services/playground/exposure"), ("PUT", "/api/tools/policy")])
    def test_a_named_account_doesnt_install_or_change_access(self, method, path):
        d = self.ask("other", "friend", path=path, method=method)
        assert not d.allowed and "owner" in d.reason

    def test_the_owner_at_home_rule_keeps_plugin_installs_for_the_owner(self):
        from backend.plugins.install import refusal
        assert refusal(self.ask("other", "friend").reason, {}) is not None

    def test_the_owner_still_installs(self):
        assert self.ask("self", "alex", path="/api/plugins/add", method="POST").reason == "this machine"

    @pytest.mark.parametrize("account", ["mallory", None, "", "Friend "])
    def test_any_other_account_still_needs_the_key(self, account):
        d = self.ask("other", account)
        assert not d.allowed and "another user account" in d.reason

    def test_nobody_is_named_by_default(self):
        d = policy().decide(peer="127.0.0.1", path="/", headers={}, owner=OWNER, peer_login=None,
                            local_user="other", local_account="friend")
        assert not d.allowed

    def test_a_named_account_cant_pass_as_tailscale_serve_of_someone_else(self):
        d = self.ask("other", "friend", headers={"tailscale-user-login": "someone@else"})
        assert not d.allowed

    def test_the_name_doesnt_matter_off_loopback(self):
        p = AccessPolicy(ApiKey(KEY), known_hosts=None, local_accounts=("friend",))
        d = p.decide(peer="203.0.113.5", path="/", headers={}, owner=OWNER, peer_login=None,
                     local_user="other", local_account="friend")
        assert not d.allowed
