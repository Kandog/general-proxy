"""FastAPI application wiring.

Request flow for /v1/*:
  1. middleware: resolve the real client IP (X-Real-IP from IIS), refuse
     oversized bodies (413) and requests without a valid API key (401);
  2. /v1/chat/completions and /v1/messages: a GovAI model (GOVAI_MODELS) is
     translated and sent to GovAI; any other model is passed through to the
     local AI server (AI_ENDPOINT);
  3. any other /v1 path is passed through to the local AI server;
  4. every chat request is written to the usage table in Oracle when it ends
     (reporting on that table is a separate service).
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import admin, anthropic_api, openai_api
from .common import request_info, safe_log
from .config import Settings, load_settings
from .recorder import Recorder
from .security import SENSITIVE_HEADERS, AuthError, check_api_key, client_ip
from .runtime import Runtime
from .runtime_config import ConfigFile, RuntimeConfig, from_settings

log = logging.getLogger("govai_proxy")

API_PREFIXES = ("/v1", "/chat/completions", "/models")


def _is_api_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in API_PREFIXES)


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    local_transport: httpx.AsyncBaseTransport | None = None,
    store: Any = None,
    config_path: str | Path | None = None,
) -> FastAPI:
    """settings: the process settings from .env. config_path: data/settings.json
    (created from .env on first start); None keeps the runtime settings in memory
    only, built from `settings` (tests). The transports replace the network for
    GovAI-kind and OpenAI-kind endpoints (tests)."""
    base = settings or load_settings()
    config_file = ConfigFile(config_path) if config_path else None
    cfg = config_file.load_or_seed(base) if config_file else from_settings(base)
    transports = {"govai": transport, "openai": local_transport}
    recorder = Recorder(cfg.apply(base), store=store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = Runtime(cfg.apply(base), cfg, transports)
        log_startup_state(app.state.runtime, base)
        recorder.store()  # report a missing Oracle configuration once, at startup
        yield
        await app.state.runtime.aclose()
        recorder.close()

    app = FastAPI(title="GovAI Proxy", version="0.3.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.base_settings = base
    app.state.recorder = recorder
    app.state.config_path = str(config_file.path) if config_file else None

    def apply_config(new_cfg: RuntimeConfig) -> None:
        """Save (if there is a settings file) and switch to new runtime settings."""
        if config_file:
            config_file.save(new_cfg)
        old = app.state.runtime
        app.state.runtime = Runtime(new_cfg.apply(base), new_cfg, transports)
        recorder.settings = app.state.runtime.settings
        old.close_later()
        log.info("routing now: %s", app.state.runtime.describe())

    app.state.apply_config = apply_config
    app.state.discovery_transport = transport  # tests: discovery talks to the fake GovAI
    app.add_middleware(Gatekeeper, get_settings=lambda: app.state.runtime.settings)

    origins = cfg.apply(base).cors_origins.strip()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if origins == "*" else [o.strip() for o in origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(openai_api.router)
    app.include_router(anthropic_api.router)
    app.include_router(admin.router)

    @app.get("/")
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.api_route("/v1", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    async def default_passthrough(request: Request, path: str = ""):
        """Every /v1 path the proxy does not handle itself goes to the default endpoint."""
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        info = request_info(request, path, body)
        backend = request.app.state.runtime.default
        if backend is None:
            return JSONResponse(status_code=404, content={"error": {
                "message": "No default endpoint is configured for this path.", "type": "not_found_error"}})
        info.route = backend.name
        return await backend.client.forward(request, path, raw, info, recorder)

    @app.exception_handler(404)
    async def not_found(request: Request, exc):
        log.info("[%s] 404 - %s %s", getattr(request.state, "client_ip", "?"), request.method, safe_log(request.url.path))
        return JSONResponse(status_code=404, content={"error": {"message": "Not found", "type": "not_found_error"}})

    return app


class Gatekeeper:
    """Pure ASGI middleware (BaseHTTPMiddleware would interfere with streamed
    responses and client-disconnect handling). Sets request.state.client_ip,
    refuses oversized bodies and /v1 requests without a valid API key. Reads
    the live settings on every request, so /admin changes apply at once."""

    def __init__(self, app, get_settings):
        self.app = app
        self.get_settings = get_settings
        self.diagnostics_done = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        settings = self.get_settings()
        request = Request(scope)
        ip = client_ip(request, settings.trusted_proxies)
        scope.setdefault("state", {})["client_ip"] = ip
        path = scope.get("path", "")

        if settings.log_forwarding_diagnostics and not self.diagnostics_done:
            self.diagnostics_done = True
            headers = {k: ("<redacted>" if k.lower() in SENSITIVE_HEADERS else v) for k, v in request.headers.items()}
            log.info("forwarding diagnostics: resolved=%s peer=%s headers=%s",
                     ip, request.client.host if request.client else None, json.dumps(headers)[:4000])

        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > settings.max_content_length:
            response = JSONResponse(status_code=413, content={"error": {"message": "Request body too large", "type": "invalid_request_error"}})
            return await response(scope, receive, send)

        if _is_api_path(path) and scope.get("method") != "OPTIONS":
            log.info("[%s] method=%s path=%s", ip, scope.get("method"), safe_log(path))
            try:
                check_api_key(request, settings.api_keys)
            except AuthError as exc:
                log.warning("[%s] %s %s - %s", ip, scope.get("method"), safe_log(path), exc.message)
                response = JSONResponse(
                    status_code=exc.status,
                    content={"type": "error", "error": {"type": "authentication_error", "message": exc.message}},
                )
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def log_startup_state(runtime: Runtime, base: Settings) -> None:
    s = runtime.settings
    log.info(
        "proxy starting | routing: %s | api_keys=%d | usage_store=%s | trusted_proxies=%s | prompt_preview=%d chars | "
        "record_non_2xx=%s | ssl_trust=%s%s | admin=%s",
        runtime.describe(), len(s.api_keys), "oracle" if base.oracle_dsn else "not configured", s.trusted_proxies,
        s.log_prompt_preview, s.record_non_2xx, s.ssl_trust, f" + {s.ssl_ca_bundle}" if s.ssl_ca_bundle else "",
        f"on for {base.admin_allowed_ips}" if base.admin_password else "off (no ADMIN_PASSWORD)",
    )
    if not s.api_keys:
        log.warning("No client API key is configured: every /v1 request will be refused.")
    for b in runtime.backends:
        if b.kind == "govai" and not b.endpoint.api_key:
            log.warning("Endpoint %s has no API key: requests for %s will fail.", b.name, ",".join(b.endpoint.models))
    if runtime.default is None:
        log.warning("No default endpoint: models no endpoint lists, and other /v1 paths, get 404.")
