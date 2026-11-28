"""Helpers shared by the OpenAI and Anthropic front ends."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Callable, TypeVar

from fastapi import Request

from .config import Settings
from .recorder import RequestInfo
from .upstream import UpstreamError

log = logging.getLogger("govai_proxy")

T = TypeVar("T")

IMAGE_PLACEHOLDER = "[image omitted: GovAI accepts text only]"
FILE_PLACEHOLDER = "[file omitted: GovAI accepts text only]"


def resolve_token(request: Request, settings: Settings) -> str:
    """GovAI token. Clients have already been checked against API_KEY by the
    middleware in app.py; the GovAI token itself always comes from .env."""
    if not settings.govai_api_key:
        raise UpstreamError(500, "GOVAI_API_KEY is not configured on the proxy.")
    return settings.govai_api_key


def request_info(request: Request, endpoint: str, body: Any) -> RequestInfo:
    body = body if isinstance(body, dict) else {}
    model = body.get("model") if isinstance(body.get("model"), str) else None
    return RequestInfo(
        client_ip=getattr(request.state, "client_ip", "unknown"),
        method=request.method,
        endpoint=endpoint,
        model=model,
        stream=bool(body.get("stream")),
    )


def is_govai_model(model: str | None, settings: Settings) -> bool:
    return bool(model) and model in settings.models


def log_request(info: RequestInfo, body: Any, raw: bytes, settings: Settings) -> None:
    """Router-style request line: size, model, user turns, start of the last user message."""
    messages = body.get("messages") if isinstance(body, dict) else None
    messages = messages if isinstance(messages, list) else []
    turns = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "user")
    preview = ""
    if settings.log_prompt_preview > 0:
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                text = c if isinstance(c, str) else next(
                    (str(x.get("text", "")) for x in c or [] if isinstance(x, dict) and x.get("type") == "text"), "")
                if text:
                    preview = text[: settings.log_prompt_preview]
    msg = f" msg={safe_log(preview, settings.log_prompt_preview)!r}" if preview else ""
    log.info("[%s] body size=%d model=%s turns=%d stream=%s route=%s%s",
             info.client_ip, len(raw), safe_log(info.model or "(none)"), turns, info.stream, info.route, msg)


def safe_log(value: Any, limit: int = 300) -> str:
    """Client-controlled text for a log line: no CR/LF (log forging), bounded."""
    text = str(value)
    if len(text) > limit:
        text = text[:limit] + "..."
    return text.encode("unicode_escape").decode("ascii")


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token)."""
    return max(1, (len(text) + 3) // 4)


def messages_chars(messages: list[dict[str, str]]) -> str:
    return "".join(m.get("content", "") for m in messages)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


async def closing(
    events: AsyncIterator[str], *upstream: AsyncIterator[Any], on_close: Callable[[], None] | None = None
) -> AsyncIterator[str]:
    """Wraps a response stream so that the upstream stream is closed when the
    response ends for any reason, including the client disconnecting, and then
    calls on_close (used to record usage)."""
    try:
        async for item in events:
            yield item
    finally:
        try:
            await events.aclose()  # type: ignore[attr-defined]
            for gen in upstream:
                await gen.aclose()  # type: ignore[attr-defined]
        finally:
            if on_close is not None:
                try:
                    on_close()
                except Exception as exc:  # bookkeeping must not break the response
                    log.warning("after-response hook failed: %s", exc)


async def prime(gen: AsyncIterator[T]) -> tuple[T | None, AsyncIterator[T]]:
    """Pull the first item so upstream errors surface before the HTTP response
    starts (and can be returned with a proper status code)."""
    try:
        first = await gen.__anext__()
    except StopAsyncIteration:
        return None, gen
    return first, gen
