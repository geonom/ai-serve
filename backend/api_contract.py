"""Breaking changes between a frozen OpenAPI schema and today's -- pure; tests tests/unit/test_api_contract_checker.py,
the frozen contract docs/contracts/openapi-v1.json checked by tests/unit/test_api_contract.py.

Owner 2026-12-03: APIs must not break; their contracts are secured by tests. A client written against the frozen
schema must keep working, so these differences break it:
- an operation (method + path) gone;
- a request field gone, its type narrowed (a type or null no longer accepted), or newly required;
- an enum value gone from a request field;
- a query / path parameter gone or newly required;
- a request body that took any extra field (OpenAI pass-through: sampling params, llama.cpp extensions) closing up;
- a promised answer field gone (where the answer has a schema at all).
Everything added is fine: new operations, optional fields, enum values, answer fields."""
import copy
import json
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Spec = Dict[str, Any]
METHODS = ("get", "post", "put", "patch", "delete")


def _resolve(spec: Spec, schema: Optional[Dict[str, Any]], depth: int = 0) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    if "$ref" in schema and depth < 20:
        name = schema["$ref"].rsplit("/", 1)[-1]
        return _resolve(spec, spec.get("components", {}).get("schemas", {}).get(name), depth + 1)
    return schema


def _types(spec: Spec, schema: Dict[str, Any]) -> Optional[Set[str]]:
    """The JSON types a schema accepts; None = anything (no type said)."""
    s = _resolve(spec, schema)
    if "anyOf" in s or "oneOf" in s:
        out: Set[str] = set()
        for sub in s.get("anyOf") or s.get("oneOf"):
            t = _types(spec, sub)
            if t is None:
                return None
            out |= t
        return out
    t = s.get("type")
    if t is None:
        return None
    out = set(t) if isinstance(t, list) else {t}
    if "integer" in out:
        out.add("integer")
    return out


def _enum(spec: Spec, schema: Dict[str, Any]) -> Optional[Set[str]]:
    s = _resolve(spec, schema)
    if "enum" in s:
        return {json.dumps(v) for v in s["enum"]}
    for sub in s.get("anyOf") or s.get("oneOf") or []:
        e = _enum(spec, sub)
        if e is not None:
            return e
    return None


def _body(spec: Spec, op: Dict[str, Any]) -> Dict[str, Any]:
    content = (op.get("requestBody") or {}).get("content") or {}
    for media in ("application/json", "multipart/form-data", "application/x-www-form-urlencoded"):
        if media in content:
            return _resolve(spec, content[media].get("schema"))
    return {}


def _answer(spec: Spec, op: Dict[str, Any]) -> Dict[str, Any]:
    for code in ("200", "201", "202"):
        content = ((op.get("responses") or {}).get(code) or {}).get("content") or {}
        if "application/json" in content:
            return _resolve(spec, content["application/json"].get("schema"))
    return {}


def _ops(spec: Spec, prefixes: Tuple[str, ...]) -> Iterable[Tuple[str, str, Dict[str, Any]]]:
    for path, ops in (spec.get("paths") or {}).items():
        if not path.startswith(prefixes):
            continue
        for method, op in ops.items():
            if method in METHODS:
                yield path, method, op


def breaking_changes(old: Spec, new: Spec, prefixes: Tuple[str, ...] = ("/v1", "/public/v1")) -> List[str]:
    out: List[str] = []
    new_paths = new.get("paths") or {}
    for path, method, op in _ops(old, prefixes):
        where = f"{method.upper()} {path}"
        nop = (new_paths.get(path) or {}).get(method)
        if nop is None:
            out.append(f"{where}: gone")
            continue
        # parameters
        nparams = {(p.get("in"), p.get("name")): p for p in nop.get("parameters") or []}
        for p in op.get("parameters") or []:
            key = (p.get("in"), p.get("name"))
            if key not in nparams:
                out.append(f"{where}: parameter {p.get('name')!r} gone")
            elif nparams[key].get("required") and not p.get("required"):
                out.append(f"{where}: parameter {p.get('name')!r} is now required")
        for key, p in nparams.items():
            if key not in {(q.get("in"), q.get("name")) for q in op.get("parameters") or []} and p.get("required"):
                out.append(f"{where}: new required parameter {p.get('name')!r}")
        # request body
        ob, nb = _body(old, op), _body(new, nop)
        if ob:
            oprops, nprops = ob.get("properties") or {}, nb.get("properties") or {}
            for name, sch in oprops.items():
                if name not in nprops:
                    # also with pass-through: the gateway would forward it instead of acting on it (keep_alive,
                    # thinking, gpu_id ...) -- its meaning would change
                    out.append(f"{where}: request field {name!r} gone")
                    continue
                ot, nt = _types(old, sch), _types(new, nprops[name])
                if ot is not None and nt is not None and not ot <= nt:
                    out.append(f"{where}: request field {name!r} no longer accepts {sorted(ot - nt)}")
                oe, ne = _enum(old, sch), _enum(new, nprops[name])
                if oe is not None and ne is not None and oe - ne:
                    out.append(f"{where}: request field {name!r} lost values {sorted(json.loads(v) for v in oe - ne)!r}")
            for name in set(nb.get("required") or []) - set(ob.get("required") or []):
                out.append(f"{where}: request field {name!r} is now required")
            if ob.get("additionalProperties") and not nb.get("additionalProperties"):
                out.append(f"{where}: no longer takes extra fields (pass-through closed)")
        # answer
        oa, na = _answer(old, op), _answer(new, nop)
        for name in (oa.get("properties") or {}):
            if name not in (na.get("properties") or {}):
                out.append(f"{where}: answer field {name!r} gone")
            # a new value in an answer field is an addition: clients must tolerate unknown values
    return out


def _refs(obj: Any, found: Set[str]) -> None:
    if isinstance(obj, dict):
        ref = obj.get("$ref")
        if isinstance(ref, str):
            found.add(ref.rsplit("/", 1)[-1])
        for v in obj.values():
            _refs(v, found)
    elif isinstance(obj, list):
        for v in obj:
            _refs(v, found)


def freeze(spec: Spec, prefixes: Tuple[str, ...] = ("/v1", "/public/v1")) -> Spec:
    """The part of a schema that is promised: these paths and the components they use."""
    paths = {p: copy.deepcopy(ops) for p, ops in sorted((spec.get("paths") or {}).items()) if p.startswith(prefixes)}
    schemas = (spec.get("components") or {}).get("schemas") or {}
    used: Set[str] = set()
    _refs(paths, used)
    todo = list(used)
    while todo:
        name = todo.pop()
        more: Set[str] = set()
        _refs(schemas.get(name), more)
        for m in more - used:
            used.add(m)
            todo.append(m)
    return {"openapi": spec.get("openapi"), "paths": paths,
            "components": {"schemas": {n: copy.deepcopy(schemas[n]) for n in sorted(used) if n in schemas}}}
