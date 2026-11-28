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
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import anthropic_api, openai_api
from .common import request_info, safe_log
from .config import Settings, load_settings
from .local_api import LocalClient
from .recorder import Recorder
from .security import SENSITIVE_HEADERS, AuthError, check_api_key, client_ip
from .upstream import GovAIClient

log = logging.getLogger("govai_proxy")

API_PREFIXES = ("/v1", "/chat/completions", "/models")


def _is_api_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in API_PREFIXES)


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    local_transport: httpx.AsyncBaseTransport | None = None,
    store: Any = None,
) -> FastAPI:
    settings = settings or load_settings()
    recorder = Recorder(settings, store=store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.govai = GovAIClient(settings, transport=transport)
        app.state.local = LocalClient(settings, transport=local_transport)
        log_startup_state(settings)
        recorder.store()  # report a missing Oracle configuration once, at startup
        yield
        await app.state.govai.aclose()
        await app.state.local.aclose()
        recorder.close()

    app = FastAPI(title="GovAI Proxy", version="0.2.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.recorder = recorder
    app.add_middleware(Gatekeeper, settings=settings)

    origins = settings.cors_origins.strip()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if origins == "*" else [o.strip() for o in origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(openai_api.router)
    app.include_router(anthropic_api.router)

    @app.get("/")
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.api_route("/v1", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    async def local_passthrough(request: Request, path: str = ""):
        """Every /v1 path the proxy does not handle itself goes to the local AI server."""
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        info = request_info(request, path, body)
        return await request.app.state.local.forward(request, path, raw, info, recorder)

    @app.exception_handler(404)
    async def not_found(request: Request, exc):
        log.info("[%s] 404 - %s %s", getattr(request.state, "client_ip", "?"), request.method, safe_log(request.url.path))
        return JSONResponse(status_code=404, content={"error": {"message": "Not found", "type": "not_found_error"}})

    return app


class Gatekeeper:
    """Pure ASGI middleware (BaseHTTPMiddleware would interfere with streamed
    responses and client-disconnect handling). Sets request.state.client_ip,
    refuses oversized bodies and /v1 requests without a valid API key."""

    def __init__(self, app, settings: Settings):
        self.app = app
        self.settings = settings
        self.diagnostics_done = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        settings = self.settings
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


def log_startup_state(settings: Settings) -> None:
    log.info(
        "proxy starting | govai=%s models=%s | local=%s | api_keys=%d | usage_store=%s | "
        "trusted_proxies=%s | prompt_preview=%d chars | record_non_2xx=%s | ssl_trust=%s%s",
        settings.govai_base_url, ",".join(settings.models), settings.local_base_url, len(settings.api_keys),
        "oracle" if settings.oracle_dsn else "not configured", settings.trusted_proxies,
        settings.log_prompt_preview, settings.record_non_2xx,
        settings.ssl_trust, f" + {settings.ssl_ca_bundle}" if settings.ssl_ca_bundle else "",
    )
    if not settings.api_keys:
        log.warning("No API_KEY (or PROXY_API_KEY) is set: every /v1 request will be refused.")
    if not settings.govai_api_key:
        log.warning("GOVAI_API_KEY is not set: requests for %s will fail.", ",".join(settings.models))
    if not settings.local_base_url.rstrip("/").endswith("/v1"):
        log.warning("AI_ENDPOINT %s does not end with /v1; local requests go to %s/chat/completions.",
                    settings.local_base_url, settings.local_base_url)
