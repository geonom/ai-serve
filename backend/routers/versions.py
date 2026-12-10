"""GET /api/versions: which parts are out of date compared with this machine -- this machine's llama-servers (also
adopted foreign ones), each device's agent and llama.cpp. Rules: backend/versions.py."""
import asyncio
import hashlib
import re
from typing import Any, Dict, List, Tuple

from fastapi import APIRouter

from backend import httpclient
from backend import versions as V
from backend.cluster.client import NodeUnreachable, agent_call
from backend.model_manager import get_llamacpp_version
from backend.state import state
from backend.version import BACKEND_VERSION

router = APIRouter()

_props_cache: Dict[Tuple[int, int], str] = {}     # (port, pid) -> build_info: a server's build never changes


def _coordinator() -> Dict[str, Any]:
    from backend.routers.cluster import _agent_bytes
    data = _agent_bytes()
    m = re.search(rb'^VERSION = "([^"]+)"', data, re.M)
    return {"backend_version": BACKEND_VERSION, "build": get_llamacpp_version().get("build_number"),
            "agent_version": m.group(1).decode() if m else None, "agent_sha256": hashlib.sha256(data).hexdigest()}


async def _instances() -> List[Dict[str, Any]]:
    out = []
    from backend.llamacpp_service import RUNTIMES
    default = RUNTIMES.default_id()
    async with httpclient.AsyncClient(timeout=2.0) as c:
        for port, info in list(state.managed_processes.items()):
            proc = info.get("process")
            if not isinstance(port, int) or (proc is not None and proc.poll() is not None):
                continue
            pid = getattr(proc, "pid", None) or info.get("pid") or 0
            build = _props_cache.get((port, pid))
            if build is None and not info.get("loading"):
                try:
                    build = (await c.get(f"http://127.0.0.1:{port}/props")).json().get("build_info")
                    if build:
                        _props_cache[(port, pid)] = build
                except Exception:
                    build = None
            out.append({"port": port, "model": str(info.get("model") or "").rsplit("/", 1)[-1], "build_info": build,
                        "origin": info.get("origin"), "runtime": info.get("runtime"),
                        "runtime_reason": info.get("runtime_reason"),
                        "default": info.get("runtime") == default if info.get("runtime") else None})
    return out


async def _device(rec) -> Dict[str, Any]:
    try:
        n = await agent_call(rec, "GET", "/v1/node", timeout=5.0)
    except NodeUnreachable:
        return {"id": rec.id, "online": False}
    return {"id": rec.id, "online": True, "agent_version": n.get("agent_version"),
            "agent_sha256": n.get("agent_sha256"), "runtime": (n.get("runtime") or {}).get("llama_server"),
            "runtime_updates": n.get("runtime_updates")}


@router.get("/api/versions", summary="What is out of date: this machine's llama-servers, each device's agent and llama.cpp")
async def versions_overview():
    from backend.routers.cluster import REGISTRY
    coord = await asyncio.to_thread(_coordinator)
    instances = await _instances()
    devices = list(await asyncio.gather(*(_device(r) for r in REGISTRY.all())))
    return V.assess(coord, instances, devices)
