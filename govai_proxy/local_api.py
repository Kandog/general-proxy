"""Pass-through to the local AI server (AI_ENDPOINT, e.g. LM Studio on :8080).

Used for every model that is not a GovAI model, and for any /v1 path the proxy
does not handle itself (embeddings, completions, ...). Bytes are streamed
through unchanged; token usage is sniffed on the way past (usage.SseUsageScanner)
and recorded once the response ends, including when the client disconnects.
"""

from __future__ import annotations

import logging
from typing import AsyncIterator
from urllib.parse import urlencode

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import usage as usage_mod
from .config import Settings
from .tls import ssl_context
from .recorder import Recorder, RequestInfo
from .security import SENSITIVE_ARGS
from .upstream_path import target_path

log = logging.getLogger("govai_proxy")

REQUEST_EXCLUDED_HEADERS = frozenset({
    "host", "content-length", "connection", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "x-api-key", "authorization", "te", "trailers",
    "transfer-encoding", "upgrade", "accept-encoding",
    # IIS / rewrite headers that mean nothing to the local server
    "x-real-ip", "x-original-url", "x-arr-log-id", "x-forwarded-for",
})
RESPONSE_EXCLUDED_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailers", "transfer-encoding", "upgrade", "content-encoding", "content-length",
})


class LocalClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=settings.upstream_connect_timeout,
                read=settings.upstream_read_timeout,
                write=60.0,
                pool=30.0,
            ),
            transport=transport,
            follow_redirects=False,
            verify=ssl_context(settings.ssl_trust, settings.ssl_ca_bundle),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def target_url(self, path: str, request: Request) -> str:
        url = self.settings.local_base_url
        clean = target_path(path)
        if clean:
            url = f"{url}/{clean}"
        query = urlencode([(k, v) for k, v in request.query_params.multi_items() if k.lower() not in SENSITIVE_ARGS])
        return f"{url}?{query}" if query else url

    def headers(self, request: Request) -> dict[str, str]:
        out = {k: v for k, v in request.headers.items() if k.lower() not in REQUEST_EXCLUDED_HEADERS}
        if self.settings.local_api_key:
            out[self.settings.local_key_header] = f"{self.settings.local_key_prefix}{self.settings.local_api_key}"
        return out

    async def list_models(self) -> list[dict]:
        """The local server's /v1/models entries, or [] if it is unreachable."""
        try:
            headers = {}
            if self.settings.local_api_key:
                headers[self.settings.local_key_header] = f"{self.settings.local_key_prefix}{self.settings.local_api_key}"
            resp = await self._client.get(f"{self.settings.local_base_url}/models", headers=headers, timeout=5.0)
            data = resp.json().get("data", []) if resp.status_code == 200 else []
            return [m for m in data if isinstance(m, dict) and m.get("id")]
        except (httpx.HTTPError, ValueError, AttributeError):
            return []

    async def forward(self, request: Request, path: str, body: bytes, info: RequestInfo, recorder: Recorder) -> Response:
        url = self.target_url(path, request)
        try:
            upstream = await self._client.send(
                self._client.build_request(request.method, url, headers=self.headers(request), content=body),
                stream=True,
            )
        except httpx.HTTPError as exc:
            log.error("[%s] %s /v1/%s - local AI request failed: %s: %s",
                      info.client_ip, request.method, path, type(exc).__name__, exc)
            return JSONResponse(status_code=502, content={"error": {
                "message": f"Local AI server unavailable at {self.settings.local_base_url}",
                "type": "api_error"}})

        log.info("[%s] local status=%s", info.client_ip, upstream.status_code)
        record = usage_mod.request_is_chat(path) and "count_tokens" not in path
        scanner = usage_mod.SseUsageScanner() if record else None
        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in RESPONSE_EXCLUDED_HEADERS}

        async def body_iter() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    if chunk:
                        if scanner is not None:
                            scanner.feed(chunk)
                        yield chunk
            except httpx.HTTPError as exc:
                log.error("[%s] local AI stream failed after status=%s after %.1fs: %s: %s",
                          info.client_ip, upstream.status_code, info.latency_ms / 1000, type(exc).__name__, exc)
                raise
            finally:
                await upstream.aclose()
                if scanner is not None:
                    scanner.finish()
                    recorder.record(info, status=upstream.status_code, model=scanner.model,
                                    usage=scanner.usage, finish_reason=scanner.finish_reason,
                                    streamed=scanner.streamed)

        return StreamingResponse(body_iter(), status_code=upstream.status_code, headers=headers)
