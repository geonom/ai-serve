"""What is out of date -- pure; the overview at GET /api/versions (backend/routers/versions.py), tests
tests/unit/test_versions.py.

Owner 2026-12-03: three times in one day an old part kept running unnoticed -- a device agent replaced on disk but
not restarted, a device on an old llama.cpp, this machine's llama.cpp pinned in a setting. Every part is compared
with this machine (the coordinator):
- a device's agent by the sha256 of its running code (reported from agent 0.2.1 on): version numbers lied ("0.1.0"
  in the repo and on the Mac were different files). An agent without a hash is judged by its version; the same
  version without a hash is "unknown", never "ok";
- llama.cpp on devices and in this machine's running servers (adopted foreign ones too, e.g. a Homebrew build) by
  build number: older = outdated, newer = differs;
- offline devices and unknown builds are listed, not counted."""
import re
from typing import Any, Dict, List, Optional


def build_of(text: Optional[str]) -> Optional[int]:
    """'b12818-a38695013' (/props build_info), 'version: x (build 12963, commit y)', 'version: 9670 (abc)'."""
    s = text or ""
    m = (re.search(r"\bbuild (\d+)", s) or re.search(r"^b(\d+)\b", s.strip())
         or re.search(r"version:\s*(\d+)\b", s))
    return int(m.group(1)) if m else None


def _version_key(v: Optional[str]):
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return None


def _build_row(kind: str, where: str, name: str, have: Optional[int], want: Optional[int], note: str = ""
               ) -> Dict[str, Any]:
    if have is None:
        status = "unknown"
    elif want is None or have == want:
        status = "ok"
    elif have < want:
        status = "outdated"
    else:
        status = "differs"
    return {"kind": kind, "where": where, "name": name, "have": f"b{have}" if have is not None else "?",
            "want": f"b{want}" if want is not None else "?", "status": status, "note": note}


def assess(coord: Dict[str, Any], instances: List[Dict[str, Any]], devices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """coord: {backend_version, build, agent_version, agent_sha256}; instances: this machine's llama-servers
    {port, model, build_info, origin}; devices: {id, online, agent_version, agent_sha256, runtime, runtime_updates}.
    -> {coordinator, items: [{kind, where, name, have, want, status, note}], outdated, differs}"""
    want = coord.get("build")
    rows: List[Dict[str, Any]] = []
    for i in instances:
        origin = i.get("origin") or ""
        note = {"adopted": "adopted: started outside ai-serve", "api_start": "started by hand"}.get(origin, "")
        row = _build_row("server", f"port {i.get('port')}", str(i.get("model") or ""),
                         build_of(i.get("build_info")), want, note)
        if i.get("runtime") and i.get("default") is False and row["status"] in ("outdated", "differs"):
            # another listed llama.cpp version, chosen for this model (backend/llamacpp_runtimes.py): meant
            row["status"] = "ok"
            row["note"] = f"llama.cpp version chosen for this model ({i.get('runtime_reason') or 'by hand'})"
        rows.append(row)
    for d in devices:
        node = str(d.get("id"))
        if not d.get("online"):
            for kind in ("agent", "runtime"):
                rows.append({"kind": kind, "where": node, "name": node, "have": "?", "want": "", "status": "offline",
                             "note": "not reachable"})
            continue
        have_v, have_sha = d.get("agent_version"), d.get("agent_sha256")
        agent = {"kind": "agent", "where": node, "name": "llama-serve-node", "have": str(have_v or "?"),
                 "want": str(coord.get("agent_version") or "?"), "note": ""}
        if have_sha:
            agent["status"] = "ok" if have_sha == coord.get("agent_sha256") else "outdated"
            if agent["status"] == "outdated":
                agent["note"] = "its code differs from this machine's agent.py (or it wasn't restarted after an update)"
        elif have_v and have_v != coord.get("agent_version"):
            older = (_version_key(have_v) or ()) < (_version_key(coord.get("agent_version")) or ())
            agent["status"] = "outdated" if older else "differs"
        else:
            agent["status"] = "unknown"
            agent["note"] = "this agent doesn't report a hash of its code (before 0.2.1)"
        rows.append(agent)
        if not d.get("runtime"):
            rows.append({"kind": "runtime", "where": node, "name": "llama.cpp", "have": "none",
                         "want": f"b{want}" if want else "?", "status": "missing", "note": "no llama.cpp installed"})
        else:
            rows.append(_build_row("runtime", node, "llama.cpp", build_of(d.get("runtime")), want,
                                   f"updates: {d.get('runtime_updates')}" if d.get("runtime_updates") else ""))
    return {"coordinator": coord, "items": rows,
            "outdated": sum(1 for r in rows if r["status"] in ("outdated", "missing")),
            "differs": sum(1 for r in rows if r["status"] == "differs")}
