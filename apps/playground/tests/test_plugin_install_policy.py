"""Installing plugins from the Playground (owner 2026-12-03, ai-serve's step B4) -- playground/policy.py.

Threat model: installing a plugin runs someone else's setup.sh on the owner's machine. Through the Playground:
- only the owner, and only at home (via local or Tailscale) -- never through the door, not even the owner: the door
  is reachable from the internet, a stolen session must not install software;
- only `{"id"}` of the plugins the Playground's own pages use (INSTALLABLE) -- never a git URL, never another id;
- the gateway decides the rest (its own checks), and a door request carries the person header, so the gateway
  refuses it too (defence in depth)."""
import json
import unittest

from playground.policy import INSTALLABLE, Refused, install_refusal, route


def body(obj):
    return json.dumps(obj).encode()


class InstallPolicy(unittest.TestCase):
    def test_routes_are_forwarded(self):
        for m, p in (("GET", "/api/plugins/available"), ("POST", "/api/plugins/add"),
                     ("GET", "/api/plugins/add/0123abcd4567"), ("POST", "/api/plugins/add/0123abcd4567/confirm"),
                     ("POST", "/api/plugins/add/0123abcd4567/decline"), ("POST", "/api/plugins/add/0123abcd4567/cancel")):
            self.assertEqual(route(m, p), p)
        with self.assertRaises(Refused):
            route("POST", "/api/plugins/add/0123abcd4567/explode")
        with self.assertRaises(Refused):
            route("GET", "/api/plugins/add")          # the list of all installs: dashboard only

    def test_the_list_is_what_the_pages_use(self):
        self.assertEqual(INSTALLABLE, {"ai-serve-image", "ai-serve-sd", "ai-serve-tts", "ai-serve-piper", "ai-serve-stt"})

    def test_owner_at_home_with_a_listed_id(self):
        for via in ("local", "tailscale"):
            self.assertIsNone(install_refusal("POST", "/api/plugins/add", body({"id": "ai-serve-piper"}), True, via))
            self.assertIsNone(install_refusal("POST", "/api/plugins/add/0123abcd4567/confirm", None, True, via))

    def test_never_through_the_door(self):
        status, msg = install_refusal("POST", "/api/plugins/add", body({"id": "ai-serve-piper"}), True, "door")
        self.assertEqual(status, 403)
        self.assertIn("home", msg)
        self.assertEqual(install_refusal("POST", "/api/plugins/add/0123abcd4567/confirm", None, True, "door")[0], 403)

    def test_never_someone_else(self):
        self.assertEqual(install_refusal("POST", "/api/plugins/add", body({"id": "ai-serve-piper"}), False, "local")[0], 403)
        self.assertEqual(install_refusal("POST", "/api/plugins/add/0123abcd4567/cancel", None, False, "local")[0], 403)

    def test_only_a_listed_id(self):
        for b in ({"url": "https://example.org/x/y"}, {"id": "ai-serve-strata"}, {"id": "ai-serve-vision"},
                  {"id": "ai-serve-piper", "url": "https://example.org/x/y"}, {"id": 1}, [], "x"):
            self.assertEqual(install_refusal("POST", "/api/plugins/add", body(b), True, "local")[0], 400, b)
        self.assertEqual(install_refusal("POST", "/api/plugins/add", b"not json", True, "local")[0], 400)
        self.assertEqual(install_refusal("POST", "/api/plugins/add", None, True, "local")[0], 400)

    def test_other_paths_are_not_its_business(self):
        self.assertIsNone(install_refusal("GET", "/api/plugins/available", None, False, "door"))
        self.assertIsNone(install_refusal("POST", "/v1/chat/completions", b"{}", False, "door"))


if __name__ == "__main__":
    unittest.main()
