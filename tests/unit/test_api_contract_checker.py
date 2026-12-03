"""backend/api_contract.py -- which differences between a frozen OpenAPI schema and today's break a client (pure).

Breaking: an operation gone; a request field gone, its type narrowed or newly required; an enum value gone; a query
or path parameter gone or newly required; a body that took any extra field (OpenAI pass-through) closing up; a
promised answer field gone. Not breaking: anything added -- new operations, optional fields, enum values, answers."""
import copy

from backend import api_contract as C


def spec(props=None, required=(), extra=True, params=None, answer=None):
    body = {"type": "object", "properties": props if props is not None else
            {"model": {"type": "string"}, "max_tokens": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
             "mode": {"type": "string", "enum": ["a", "b"]}}, "required": list(required)}
    if extra:
        body["additionalProperties"] = True
    op = {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Req"}}}},
          "parameters": params if params is not None else [{"name": "keep", "in": "query", "required": False}],
          "responses": {"200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Ans"}}}}}}
    return {"paths": {"/v1/x": {"post": op}},
            "components": {"schemas": {"Req": body, "Ans": answer or {"type": "object", "properties": {
                "id": {"type": "string"}, "data": {"type": "array"}}}}}}


OLD = spec()


def breaks(new):
    return C.breaking_changes(OLD, new, prefixes=("/v1",))


def test_identical_is_fine():
    assert breaks(copy.deepcopy(OLD)) == []


def test_additions_are_fine():
    new = spec(props={**OLD["components"]["schemas"]["Req"]["properties"], "new": {"type": "string"}})
    new["paths"]["/v1/y"] = {"get": {"responses": {}}}
    new["components"]["schemas"]["Req"]["properties"]["mode"]["enum"].append("c")
    new["components"]["schemas"]["Ans"]["properties"]["extra"] = {"type": "string"}
    assert breaks(new) == []


def test_operation_gone():
    new = copy.deepcopy(OLD)
    new["paths"]["/v1/x"] = {"get": new["paths"]["/v1/x"]["post"]}
    assert any("POST /v1/x" in b for b in breaks(new))


def test_request_field_gone_or_narrowed_or_now_required():
    props = dict(OLD["components"]["schemas"]["Req"]["properties"])
    del props["mode"]
    assert any("mode" in b for b in breaks(spec(props=props)))
    props = dict(OLD["components"]["schemas"]["Req"]["properties"], max_tokens={"type": "integer"})   # null no more
    assert any("max_tokens" in b for b in breaks(spec(props=props)))
    assert any("model" in b and "required" in b for b in breaks(spec(required=["model"])))


def test_enum_value_gone():
    props = dict(OLD["components"]["schemas"]["Req"]["properties"], mode={"type": "string", "enum": ["a"]})
    assert any("'b'" in b for b in breaks(spec(props=props)))


def test_parameters():
    assert any("keep" in b for b in breaks(spec(params=[])))
    assert any("keep" in b for b in breaks(spec(params=[{"name": "keep", "in": "query", "required": True}])))


def test_pass_through_closing_is_breaking():
    assert any("extra" in b for b in breaks(spec(extra=False)))


def test_answer_field_gone():
    assert any("data" in b for b in breaks(spec(answer={"type": "object", "properties": {"id": {"type": "string"}}})))


def test_only_the_given_prefixes():
    new = copy.deepcopy(OLD)
    OLD2 = copy.deepcopy(OLD)
    OLD2["paths"]["/api/internal"] = {"get": {"responses": {}}}
    assert C.breaking_changes(OLD2, new, prefixes=("/v1",)) == []


def test_freeze_keeps_only_the_prefixes_and_what_they_use():
    full = copy.deepcopy(OLD)
    full["paths"]["/api/internal"] = {"get": {"responses": {}}}
    full["components"]["schemas"]["Unused"] = {"type": "object"}
    frozen = C.freeze(full, prefixes=("/v1",))
    assert list(frozen["paths"]) == ["/v1/x"] and set(frozen["components"]["schemas"]) == {"Req", "Ans"}
