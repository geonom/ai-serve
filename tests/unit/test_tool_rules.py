"""The tool hub's rules (backend/plugins/tool_rules.py, pure): which agent tool may run, when a person must confirm,
and that a confirmation is one exact call by one person, once. Written before the rules (owner 2026-12-10: tools of
other plugins for the assistant and other agents through the gateway; outward actions only after the person says
yes)."""
import pytest

from backend.plugins import tool_rules as R

READ = {"id": "web_fetch", "plugin": "search", "risk": "read", "available": True}
EXTERNAL = {"id": "send_mail", "plugin": "mail", "risk": "external", "available": True}
EXECUTE = {"id": "run_code", "plugin": "sandbox", "risk": "execute", "available": True}
CATALOG = [READ, EXTERNAL, EXECUTE]


# ---------------------------------------------------------------- policy

def test_nothing_runs_just_because_a_plugin_offers_it():
    p = R.ToolPolicy.empty()
    for tool in CATALOG:
        assert p.mode(tool["id"]) == "off"
        with pytest.raises(R.ToolRefusal) as e:
            R.decide(tool, p)
        assert e.value.status == 403


def test_enabling_picks_the_careful_mode_by_risk():
    assert R.enabled_mode("read") == "auto"
    assert R.enabled_mode("write") == "auto"
    assert R.enabled_mode("external") == "ask"
    assert R.enabled_mode("execute") == "ask"
    assert R.enabled_mode("unheard-of") == "ask"


def test_decide_by_mode():
    p = R.ToolPolicy({"web_fetch": "auto", "send_mail": "ask", "run_code": "auto"})
    assert R.decide(READ, p) == "call"
    assert R.decide(EXTERNAL, p) == "confirm"
    assert R.decide(EXECUTE, p) == "call"      # the owner chose auto for it explicitly


def test_unknown_and_unavailable_tools():
    p = R.ToolPolicy({"web_fetch": "auto"})
    with pytest.raises(R.ToolRefusal) as e:
        R.decide(None, p)
    assert e.value.status == 404
    with pytest.raises(R.ToolRefusal) as e:
        R.decide({**READ, "available": False}, p)
    assert e.value.status == 503


def test_policy_file_is_read_entry_by_entry():
    p, errors = R.ToolPolicy.parse({"tools": {"web_fetch": "auto", "send_mail": "sometimes", "bad name!": "auto",
                                              "run_code": "ask"}})
    assert p.mode("web_fetch") == "auto" and p.mode("run_code") == "ask"
    assert p.mode("send_mail") == "off"                  # a broken entry is off, never on
    assert len(errors) == 2
    assert R.ToolPolicy.parse("nonsense")[0].modes == {}
    assert R.ToolPolicy.parse({"tools": []})[0].modes == {}


def test_policy_changes_are_checked_and_round_trip():
    p = R.ToolPolicy.empty().with_mode("web_fetch", "auto").with_mode("send_mail", "ask")
    assert R.ToolPolicy.parse(p.to_json())[0] == p
    assert p.with_mode("web_fetch", "off").mode("web_fetch") == "off"
    assert "web_fetch" not in p.with_mode("web_fetch", "off").to_json()["tools"]   # off = not written
    for bad in (("web_fetch", "yes"), ("bad name!", "auto"), ("", "auto"), ("x" * 65, "auto")):
        with pytest.raises(R.ToolRefusal):
            p.with_mode(*bad)


def test_policy_update_body():
    assert R.parse_policy_update({"tools": {"web_fetch": "auto", "send_mail": "off"}}) == \
        {"web_fetch": "auto", "send_mail": "off"}
    for bad in ({}, {"tools": {}}, {"tools": {"a": "yes"}}, {"tools": "auto"}, [], {"tools": {"a": "auto"}, "x": 1}):
        with pytest.raises(R.ToolRefusal):
            R.parse_policy_update(bad)


# ---------------------------------------------------------------- arguments and results

def test_arguments_must_be_a_small_object():
    assert R.check_arguments({"q": "weather"}) == {"q": "weather"}
    assert R.check_arguments(None) == {}
    for bad in ([1], "x", 3, {"q": "x" * (R.MAX_ARGUMENT_BYTES + 1)}):
        with pytest.raises(R.ToolRefusal) as e:
            R.check_arguments(bad)
        assert e.value.status in (400, 413)


def test_call_body():
    assert R.parse_call({"name": "web_fetch", "arguments": {"url": "https://example.org"}}) == \
        ("web_fetch", {"url": "https://example.org"})
    assert R.parse_call({"name": "web_fetch"}) == ("web_fetch", {})
    for bad in ({}, {"name": 3}, {"name": "bad name!"}, {"name": "a", "arguments": []}, {"name": "a", "x": 1}, []):
        with pytest.raises(R.ToolRefusal):
            R.parse_call(bad)


def test_results_are_capped_and_shaped():
    out = R.shape_result({"content": [{"type": "text", "text": "hi"}, {"type": "image", "data": "x" * 10}],
                          "structuredContent": {"a": 1}, "isError": False, "extra": 1})
    assert out == {"content": [{"type": "text", "text": "hi"}], "structuredContent": {"a": 1}, "isError": False}
    big = R.shape_result({"content": [{"type": "text", "text": "y" * (R.MAX_RESULT_CHARS + 10)}],
                          "structuredContent": {"t": "z" * (R.MAX_RESULT_CHARS + 10)}})
    assert len(big["content"][0]["text"]) <= R.MAX_RESULT_CHARS + 40 and "cut" in big["content"][0]["text"]
    assert "structuredContent" not in big
    assert R.shape_result("nonsense") == {"content": [], "isError": True}


# ---------------------------------------------------------------- confirmations

def _book():
    ids = iter(f"c{i:022d}" for i in range(1000))
    return R.Confirmations(new_id=lambda: next(ids))


def test_a_confirmation_runs_exactly_the_stored_call_once():
    book = _book()
    c = book.create(EXTERNAL, {"to": "a@example.org"}, person="owner", now=100.0)
    assert c.state == "pending" and c.expires_at == 100.0 + R.CONFIRM_TTL_S
    assert [x.id for x in book.pending("owner", now=101.0)] == [c.id]
    taken = book.decide(c.id, "owner", allow=True, now=102.0)
    assert taken.arguments == {"to": "a@example.org"} and taken.tool == "send_mail" and taken.plugin == "mail"
    assert taken.state == "allowed"
    with pytest.raises(R.ToolRefusal) as e:          # never twice
        book.decide(c.id, "owner", allow=True, now=103.0)
    assert e.value.status == 409
    assert book.pending("owner", now=103.0) == []


def test_the_stored_arguments_cannot_be_changed_afterwards():
    book = _book()
    args = {"to": "a@example.org", "cc": ["b@example.org"]}
    c = book.create(EXTERNAL, args, person="owner", now=0.0)
    args["to"] = "evil@example.org"
    args["cc"].append("evil@example.org")
    assert book.decide(c.id, "owner", allow=True, now=1.0).arguments == {"to": "a@example.org", "cc": ["b@example.org"]}


def test_only_the_person_who_asked_decides():
    book = _book()
    c = book.create(EXTERNAL, {}, person="anna", now=0.0)
    with pytest.raises(R.ToolRefusal) as e:
        book.decide(c.id, "ben", allow=True, now=1.0)
    assert e.value.status == 404                          # someone else's: as if it didn't exist
    assert book.pending("ben", now=1.0) == []
    assert [x.id for x in book.pending("anna", now=1.0)] == [c.id]


def test_declined_and_expired():
    book = _book()
    c = book.create(EXTERNAL, {}, person="owner", now=0.0)
    assert book.decide(c.id, "owner", allow=False, now=1.0).state == "declined"
    old = book.create(EXTERNAL, {}, person="owner", now=0.0)
    with pytest.raises(R.ToolRefusal) as e:
        book.decide(old.id, "owner", allow=True, now=R.CONFIRM_TTL_S + 1)
    assert e.value.status == 410
    with pytest.raises(R.ToolRefusal) as e:
        book.decide("c" + "9" * 22, "owner", allow=True, now=1.0)
    assert e.value.status == 404


def test_not_too_many_open_questions_per_person():
    book = _book()
    for i in range(R.MAX_PENDING_PER_PERSON):
        book.create(EXTERNAL, {"i": i}, person="owner", now=float(i))
    with pytest.raises(R.ToolRefusal) as e:
        book.create(EXTERNAL, {}, person="owner", now=50.0)
    assert e.value.status == 429
    book.create(EXTERNAL, {}, person="anna", now=50.0)    # others aren't affected
    # expired ones make room again
    book.create(EXTERNAL, {}, person="owner", now=R.CONFIRM_TTL_S + 100.0)


def test_status_of_a_confirmation_for_its_person():
    book = _book()
    c = book.create(EXTERNAL, {}, person="owner", now=0.0)
    assert book.get(c.id, "owner", now=1.0).state == "pending"
    assert book.get(c.id, "owner", now=R.CONFIRM_TTL_S + 1).state == "expired"
    with pytest.raises(R.ToolRefusal):
        book.get(c.id, "anna", now=1.0)


def test_confirmation_ids_are_long_and_random():
    c = R.Confirmations().create(EXTERNAL, {}, person="owner", now=0.0)
    assert len(c.id) >= 22 and R.CONFIRMATION_ID.match(c.id)
    assert c.public() == {"id": c.id, "tool": "send_mail", "plugin": "mail", "risk": "external",
                          "arguments": {}, "state": "pending", "created_at": 0.0, "expires_at": R.CONFIRM_TTL_S}


def test_the_result_is_kept_for_the_one_who_asked():
    book = _book()
    c = book.create(EXTERNAL, {}, person="owner", now=0.0)
    book.decide(c.id, "owner", allow=True, now=1.0)
    book.finish(c.id, {"content": [{"type": "text", "text": "sent"}], "isError": False}, now=2.0)
    got = book.get(c.id, "owner", now=3.0)
    assert got.state == "done" and got.result["content"][0]["text"] == "sent"
    assert got.public()["result"]["content"][0]["text"] == "sent"
    # decided ones are forgotten after a while
    assert book.get(c.id, "owner", now=2.0 + R.KEEP_DECIDED_S - 1).state == "done"
    with pytest.raises(R.ToolRefusal):
        book.get(c.id, "owner", now=2.0 + R.KEEP_DECIDED_S + 1)


def test_a_failed_call_is_kept_as_failed():
    book = _book()
    c = book.create(EXTERNAL, {}, person="owner", now=0.0)
    book.decide(c.id, "owner", allow=True, now=1.0)
    book.finish(c.id, {"content": [{"type": "text", "text": "mail server down"}], "isError": True}, now=2.0)
    assert book.get(c.id, "owner", now=3.0).state == "failed"


# ---------------------------------------------------------------- tools that always ask (owner 2026-12-10: sending
# mail only after an explicit yes -- a plugin can say so, and then not even the owner's "auto" skips the question)

def test_a_tool_that_always_asks_never_runs_on_its_own():
    send = {"id": "send_mail", "plugin": "mail", "risk": "external", "available": True, "always_ask": True}
    p = R.ToolPolicy({"send_mail": "auto"})
    assert R.decide(send, p) == "confirm"
    with pytest.raises(R.ToolRefusal):
        R.decide(send, R.ToolPolicy({}))          # off stays off
    assert R.effective_mode(send, "auto") == "ask" and R.effective_mode(send, "off") == "off"
    assert R.effective_mode(READ, "auto") == "auto"



def test_a_named_file_gets_its_gateway_address_only_with_a_plain_id():
    fid = "AbCdEfGhIjKlMnOpQrStUvWx"
    out = R.shape_result({"content": [], "structuredContent": {"file": {"id": fid}}}, plugin="web")
    assert out["structuredContent"]["file"]["url"] == f"/v1/tools/files/web/{fid}"
    for bad in ("../../x", "short", "a" * 100, 5, None):
        out = R.shape_result({"content": [], "structuredContent": {"file": {"id": bad}}}, plugin="web")
        assert "url" not in out["structuredContent"]["file"]
    out = R.shape_result({"content": [], "structuredContent": {"file": {"id": fid}}})        # no plugin: as it was
    assert "url" not in out["structuredContent"]["file"]


def test_file_ids_and_types():
    assert R.file_id_ok("AbCdEfGhIjKlMnOpQrStUvWx") and R.file_id_ok("a-b_c" * 5)
    assert not any(R.file_id_ok(x) for x in ("", "short", "a" * 65, "a/b" * 10, "a.b" * 10, None))
    assert R.FILE_TYPES[:5] == ("image/jpeg", "image/png", "image/gif", "image/webp", "application/pdf")
    assert "application/vnd.openxmlformats-officedocument.presentationml.presentation" in R.FILE_TYPES   # pptx
    assert "text/html" not in R.FILE_TYPES and "application/zip" not in R.FILE_TYPES


def test_the_bytes_must_be_what_the_type_says():
    docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert R.file_bytes_ok(docx, b"PK\x03\x04rest") and R.file_bytes_ok("application/pdf", b"%PDF-1.7")
    assert R.file_bytes_ok("image/webp", b"RIFF1234WEBPVP8 ")
    assert not R.file_bytes_ok(docx, b"<html><script>")
    assert not R.file_bytes_ok("application/pdf", b"PK\x03\x04")
    assert not R.file_bytes_ok("text/html", b"<html>")
