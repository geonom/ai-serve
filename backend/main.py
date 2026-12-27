"""Slim orchestrator — logging, app, middleware, routers, static mount."""
import asyncio
import logging
import os
import logging.handlers
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import API_KEY, FRONTEND_DIR, LOGS_DIR
from backend.model_manager import scan_existing_llama_servers
from backend.state import state

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# Endpoints polled every few seconds by the dashboard UI (and internally by
# /api/status, which itself fires an httpx /health check per instance) —
# logging every hit at INFO drowns out anything worth seeing within hours.
_NOISY_POLL_PATHS = (
    "/api/gpu/status", "/api/status", "/health",
    "/api/system/status", "/api/tts/status",
)


class _QuietPollingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            method, path, status = args[1], args[2], args[4]
            if method == "GET" and status == 200 and any(
                str(path).startswith(p) for p in _NOISY_POLL_PATHS
            ):
                return False
        return True


_backend_log_path = f"{LOGS_DIR}/backend.log"
_file_handler = logging.handlers.RotatingFileHandler(
    _backend_log_path, maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
_fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
_file_handler.setFormatter(_fmt)
_console_handler = logging.StreamHandler(sys.stderr)
_console_handler.setFormatter(_fmt)
root_logger = logging.getLogger()
# LLAMA_SERVE_LOG_TO_FILE=0 keeps logs/backend.log clean -- set by the unit tests,
# whose deliberate bad requests ("secret /some/private path", testclient 401s) used
# to land in the live log and read like real incidents.
root_logger.handlers = ([_file_handler] if os.getenv("LLAMA_SERVE_LOG_TO_FILE", "1") != "0" else []) + [_console_handler]
root_logger.setLevel(logging.INFO)
logger = logging.getLogger("ai-serve-ui")

logging.getLogger("uvicorn.access").addFilter(_QuietPollingFilter())
# httpx logs an INFO line for every internal /health probe (issued once per
# instance on every /api/status poll) — not useful, just noise.
logging.getLogger("httpx").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    for logger_name in ["uvicorn", "uvicorn.access", "uvicorn.error"]:
        lg = logging.getLogger(logger_name)
        if _file_handler not in lg.handlers:
            lg.addHandler(_file_handler)
    # where the event loop gets stuck, once a minute in the log (backend/loop_watch.py)
    from backend.loop_watch import LoopWatch
    loop_watch = LoopWatch()
    loop_watch.start(asyncio.get_running_loop())
    # AI_SERVE_NO_ADOPT=1: a test gateway beside the real one (with AI_SERVE_MULTI) leaves the real one alone -- it
    # adopts none of its model servers (its keep-alive timers would stop them) and changes no exposure (its own empty
    # service_exposure.json would take the real one's Tailscale routes away)
    test_gateway = os.environ.get("AI_SERVE_NO_ADOPT", "").strip() not in ("", "0", "false", "no")
    if not test_gateway:
        scan_existing_llama_servers()
    else:
        logger.warning("AI_SERVE_NO_ADOPT: running llama-servers are not adopted, exposure is left as it is")
    try:
        if test_gateway:
            raise RuntimeError("test gateway (AI_SERVE_NO_ADOPT): exposure left alone")
        # Owner gates live in this process; Serve routes persist in tailscaled.
        from backend.routers import services as services_router
        errors = await services_router.apply_exposure()
        if errors:
            logger.warning(f"Service exposure not fully applied: {errors}")
    except Exception as e:
        logger.warning(f"Service exposure restore failed: {e}")
    # Stops device instances the gateway started once they've been idle (never deletes files)
    from backend.cluster.service import SERVICE as _cluster
    reaper_task = asyncio.create_task(_cluster.run_reaper())

    async def _warm_model_traits():
        # GET /v1/llm/models reads every GGUF header once (~15 s for ~100 files); do it now, not on first use
        try:
            from backend.model_manager import get_model_traits
            from backend.routers.dashboard import list_models
            paths = [m["path"] for m in (await list_models())["models"]]
            await asyncio.get_running_loop().run_in_executor(None, lambda: [get_model_traits(p) for p in paths])
            # and which LoRA adapters fit which model (reads the headers of models of an adapter's architecture, ~4 s)
            from backend import llm_adapters
            from backend.config import LORA_DIRS
            rows = [(p, (get_model_traits(p) or {}).get("arch")) for p in paths]
            await asyncio.to_thread(llm_adapters.offers_for, rows, LORA_DIRS)
            from backend.model_manager import HEADER_CACHE
            await asyncio.to_thread(HEADER_CACHE.save)   # the next start begins with these answers
        except Exception as e:
            logger.warning(f"Warming model traits failed: {e}")
    warm_task = asyncio.create_task(_warm_model_traits())
    try:
        # Services switched to autostart in the dashboard
        from backend.routers import services as services_router
        await services_router.run_autostart()
    except Exception as e:
        logger.warning(f"Service autostart failed: {e}")
    yield
    reaper_task.cancel()
    warm_task.cancel()
    try:
        from backend.routers import services as services_router
        await services_router.GATES.stop_all()
    except Exception as e:
        logger.warning(f"Stopping service gates failed: {e}")
    # Deliberately NOT terminating managed llama-server processes here.
    # They're started with start_new_session=True specifically so they survive
    # this process exiting -- scan_existing_llama_servers()
    # re-adopt them on the next startup (see their own docstrings), and
    # get_status()'s self-heal prunes anything that actually died. This shutdown
    # hook used to call proc.terminate() on everything unconditionally, which
    # defeated that adoption path for every *graceful* shutdown (including a
    # routine `touch restart.flag` reload) -- confirmed live: a restart.flag
    # cycle killed every loaded model, forcing a full cold reload on the next
    # request, even though the whole adoption mechanism exists to avoid exactly
    # that. Only closing our own log file handles here, which is harmless --
    # the child processes hold their own fd to the same file regardless.
    for info in state.managed_processes.values():
        log_file = info.get("log_file")
        if log_file:
            try:
                log_file.close()
            except Exception:
                pass
    # TTS workers belong to tts-serve now (it terminates them on its own shutdown).


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="AI-Serve Dashboard API", version="1.0.0", lifespan=lifespan)

# notices about how a request was taken (X-AI-Serve-Notice; backend/notice_header.py), readable by browser callers
from backend.notice_header import NOTICE_HEADER, NoticeHeaderMiddleware  # noqa: E402
app.add_middleware(NoticeHeaderMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[NOTICE_HEADER],
)
# Who may use the dashboard/APIs: this machine, the Tailscale owner's devices, others
# only with LLAMA_SERVE_API_KEY; open paths (none by default) check their own credentials.
# Rules in backend/access/policy.py.
from backend.access.middleware import AccessMiddleware
from backend.access.policy import AccessPolicy, ApiKey
from backend.network import NoneProvider, ProviderError, active, load_provider, set_active
from backend.config import NETWORK_CONFIG_FILE, NETWORK_PROVIDER

try:
    NETWORK = load_provider(NETWORK_PROVIDER, NETWORK_CONFIG_FILE)
except ProviderError as e:  # fail closed: no private network, loopback + API key only
    logger.error(f"Network provider unusable ({e}) -- only this machine and the API key get in")
    NETWORK = NoneProvider()
set_active(NETWORK)
# asks the active provider per request (not one bound at import), so it can be replaced without a restart
from backend.access.hosts import known_hosts  # noqa: E402  (Host/Origin check: DNS rebinding, cross-site requests)
# other accounts on this machine the owner trusts (comma list of account names): like the owner, may start and stop,
# but not install or change access (owner 2026-12-22; backend/access/policy.py NOT_FOR_TRUSTED_ACCOUNTS)
LOCAL_ACCOUNTS = [a.strip() for a in os.getenv("AI_SERVE_LOCAL_ACCOUNTS", "").split(",") if a.strip()]
_access = AccessPolicy(ApiKey(API_KEY), is_private=lambda ip: active().is_private(ip), known_hosts=known_hosts,
                       local_accounts=LOCAL_ACCOUNTS)
from backend.access.localuser import who as _local_user  # noqa: E402
app.add_middleware(AccessMiddleware, policy=_access,
                   owner=lambda: active().owner(), whois=lambda ip: active().identify(ip),
                   local_user=_local_user)     # another account on this machine isn't the owner (security review)

# /v1 refusals also carry OpenAI's error object next to `detail` (backend/api_errors.py, docs/contracts/v1.md)
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.encoders import jsonable_encoder  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402
from backend.api_errors import error_object, wants_error_object  # noqa: E402


@app.exception_handler(StarletteHTTPException)
async def _http_error(request, exc):
    if not wants_error_object(request.url.path):
        return await http_exception_handler(request, exc)
    return JSONResponse({"detail": exc.detail, "error": error_object(exc.status_code, exc.detail)},
                        status_code=exc.status_code, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def _validation_error(request, exc):
    if not wants_error_object(request.url.path):
        return await request_validation_exception_handler(request, exc)
    detail = jsonable_encoder(exc.errors())
    return JSONResponse({"detail": detail, "error": error_object(422, detail)}, status_code=422)

# Routers — order matters only for duplicate paths (first registered wins)
from backend.routers import advice, audio_jobs, cluster, comfyui_compat, dashboard, gpu, gateway, hf_download, llm_formats, media, coordination, ocr, overview, plugins, services, smoketest, video_jobs, vision  # noqa: E402
from backend.routers import versions as versions_router  # noqa: E402
from backend.routers import llamacpp as llamacpp_router  # noqa: E402
from backend.routers import tools as tools_router  # noqa: E402
from backend.routers import notices as notices_router  # noqa: E402
from backend.routers import assistant_jobs  # noqa: E402

app.include_router(dashboard.router)
app.include_router(cluster.router)
app.include_router(gpu.router)
app.include_router(gateway.router)
app.include_router(llm_formats.router)
app.include_router(audio_jobs.router)
app.include_router(video_jobs.router)
app.include_router(media.router)
app.include_router(ocr.router)
app.include_router(services.router)
app.include_router(overview.router)
app.include_router(coordination.router)
app.include_router(smoketest.router)
app.include_router(plugins.router)
app.include_router(hf_download.router)
app.include_router(comfyui_compat.router)
app.include_router(vision.router)
app.include_router(advice.router)
app.include_router(versions_router.router)
app.include_router(llamacpp_router.router)
app.include_router(tools_router.router)
app.include_router(notices_router.router)
app.include_router(assistant_jobs.router)

# parts only the developer's own setup has (not in the public release): they add their routes, middleware and
# open paths here, before the frontend is mounted
try:
    from backend import private as _private  # noqa: E402
except ImportError:
    _private = None
if _private is not None:
    _private.install(app, _access)

# Static UI — must be last so /api and /v1 routes take priority
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static")


GRACEFUL_SHUTDOWN_S = 10


if __name__ == "__main__":
    # a dead route (an IPv6 address nothing gets through) can't hang a download: sdk/netfix (also in every plugin)
    from sdk.netfix import sitecustomize as _netfix
    _netfix.install()
    # voice clips are converted with the ffmpeg program: the bundled one (imageio-ffmpeg) when the machine has none
    from backend import ffmpeg_tool as _ffmpeg
    _ffmpeg.ensure()
    # X-Forwarded-For is honoured only from loopback (Tailscale Serve/Funnel proxy from
    # there) -- the access policy relies on that: a rewritten peer was loopback.
    # timeout_graceful_shutdown (2026-12-03): a restart waited without end for a dashboard tab's open connections and
    # took no new requests meanwhile (~4 min down until SIGINT); children survive either way.
    from backend.config import GATEWAY_HOST, GATEWAY_PORT
    # one ai-serve per user on this machine (owner 2026-12-08); AI_SERVE_MULTI=1 lets a second one run (development).
    # Exit code 3: launcher.sh doesn't restart a gateway that ended without its restart flag.
    from pathlib import Path
    from backend import instance_lock
    _instance = instance_lock.acquire(home=str(Path(__file__).resolve().parent.parent), port=GATEWAY_PORT)
    if not _instance.ok:
        print(instance_lock.refusal(_instance.other), file=sys.stderr, flush=True)
        logger.error(instance_lock.refusal(_instance.other))
        sys.exit(3)
    if _instance.other:
        logger.warning(f"AI_SERVE_MULTI: another ai-serve runs too (folder {_instance.other.get('home')}, "
                       f"port {_instance.other.get('port')}) -- each uses only its own plugins")
    uvicorn.run(app, host=GATEWAY_HOST, port=GATEWAY_PORT, proxy_headers=True, forwarded_allow_ips="127.0.0.1",
                timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S)
