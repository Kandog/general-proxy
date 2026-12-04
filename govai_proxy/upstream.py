"""Client for GovAI's POST /chat/completions.

GovAI accepts only a subset of OpenAI's request (string-only message content,
no tools, `stop` as a single string, no `stream_options`) and documents its
response only as "string". This module builds requests GovAI accepts and reads
its responses defensively: OpenAI-style JSON, OpenAI-style SSE, or plain text.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

from .config import Settings
from .tls import ssl_context

log = logging.getLogger("govai_proxy.upstream")

ALLOWED_ROLES = {"system", "user", "assistant"}


def _clip(text: str, limit: int = 20000) -> str:
    if len(text) <= limit:
        return text
    return f"[... {len(text) - limit} earlier chars omitted ...]\n" + text[-limit:]


class UpstreamError(Exception):
    def __init__(self, status: int, message: str, body: Any = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.body = body


@dataclass
class Completion:
    text: str = ""
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


@dataclass
class Delta:
    text: str = ""
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


@dataclass
class StreamStats:
    """Filled in by GovAIClient.stream() when the stream ends."""

    status: int = 200
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    model: str | None = None  # the model that answered (differs after a timeout fallback)


# GovAI's gateway (and Cloudflare in front of it) answers these when the model
# sends nothing for about 30 seconds.
TIMEOUT_STATUSES = {504, 524}


@dataclass
class ChatRequest:
    """A request already reduced to what GovAI understands."""

    model: str
    messages: list[dict[str, str]]  # {"role": system|user|assistant, "content": str}
    params: dict[str, Any] = field(default_factory=dict)

    def payload(self, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": self.messages}
        body.update(self.params)
        if stream:
            body["stream"] = True
        return body


def resolve_model(requested: str | None, settings: Settings) -> str:
    if requested and requested in settings.models:
        return requested
    return settings.default_model


def build_params(
    settings: Settings,
    *,
    temperature: Any = None,
    top_p: Any = None,
    max_tokens: Any = None,
    stop: Any = None,
    presence_penalty: Any = None,
    frequency_penalty: Any = None,
    user: Any = None,
) -> dict[str, Any]:
    """Keep only parameters GovAI documents, coerced into its accepted shapes."""
    params: dict[str, Any] = {}
    if isinstance(temperature, (int, float)):
        params["temperature"] = min(max(float(temperature), 0.0), 2.0)
    if isinstance(top_p, (int, float)):
        params["top_p"] = min(max(float(top_p), 0.0), 1.0)
    if isinstance(max_tokens, int) and max_tokens > 0:
        if settings.max_tokens_cap > 0:
            max_tokens = min(max_tokens, settings.max_tokens_cap)
        params["max_completion_tokens"] = max_tokens
    if isinstance(stop, list):
        stop = next((s for s in stop if isinstance(s, str) and s), None)
    if isinstance(stop, str) and stop:
        params["stop"] = stop
    if isinstance(presence_penalty, (int, float)):
        params["presence_penalty"] = min(max(float(presence_penalty), -2.0), 2.0)
    if isinstance(frequency_penalty, (int, float)):
        params["frequency_penalty"] = min(max(float(frequency_penalty), -2.0), 2.0)
    if isinstance(user, str) and user:
        params["user"] = user
    return params


def normalize_messages(messages: list[dict[str, str]], system_prefix: str = "") -> list[dict[str, str]]:
    """Merge consecutive same-role messages and drop empty ones.

    System messages are gathered at the front (some upstream models reject a
    system message in the middle of a conversation). `system_prefix`, if
    given, opens the system prompt.
    """
    system_parts: list[str] = [system_prefix] if system_prefix.strip() else []
    out: list[dict[str, str]] = []
    for msg in messages:
        role = msg["role"] if msg["role"] in ALLOWED_ROLES else "user"
        content = msg.get("content") or ""
        if role == "system":
            if content.strip():
                system_parts.append(content)
            continue
        if not content.strip():
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    if not out or out[0]["role"] != "user":
        # Chat models generally expect the conversation to open with a user turn.
        out.insert(0, {"role": "user", "content": "(conversation start)"})
    if system_parts:
        out.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return out


def _usage(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    if not isinstance(prompt, int) and not isinstance(completion, int):
        return None
    prompt = prompt if isinstance(prompt, int) else 0
    completion = completion if isinstance(completion, int) else 0
    return {"prompt_tokens": prompt, "completion_tokens": completion}


def _error_message(body: Any, fallback: str) -> str:
    if isinstance(body, dict):
        err = body.get("error", body.get("message"))
        if isinstance(err, str):
            details = body.get("details")
            return f"{err}: {details}" if details else err
        if isinstance(err, dict):
            msg = err.get("message")
            details = err.get("details")
            if msg:
                return f"{msg}: {details}" if details else str(msg)
            # Laravel MessageBag: {"field": ["problem", ...]}
            parts = [f"{k}: {'; '.join(map(str, v))}" for k, v in err.items() if isinstance(v, list)]
            if parts:
                return "Validation failed - " + " | ".join(parts)
    if isinstance(body, str) and body.strip():
        return body.strip()[:2000]
    return fallback


def _html_title(text: str) -> str | None:
    """The <title> of an HTML error page (GovAI answers some errors with its web
    app's HTML page rather than JSON), or None when the text is not HTML."""
    if "<html" not in text[:2000].lower() and "<!doctype html" not in text[:200].lower():
        return None
    m = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
    return " ".join(m.group(1).split()) if m else "HTML error page"


def upstream_error(status: int, body_text: str, payload: dict[str, Any], started: float) -> "UpstreamError":
    """An UpstreamError with a message a person (or an agent) can act on."""
    model = payload.get("model")
    chars = sum(len(m.get("content", "")) for m in payload.get("messages", []))
    elapsed = time.monotonic() - started
    title = _html_title(body_text)
    body = _parse_json(body_text) if title is None else body_text
    detail = title or _error_message(body, f"GovAI returned HTTP {status}")
    if status in TIMEOUT_STATUSES or "time-out" in detail.lower() or "timeout" in detail.lower():
        message = (
            f"GovAI timed out (HTTP {status} after {elapsed:.0f}s): GovAI's gateway closes a request that sends "
            f"nothing for about 30 seconds, and {model} took longer than that before writing its first word "
            f"({chars:,} characters of input). Send less, or use a faster non-reasoning model such as gpt-4.1 "
            f"for large inputs."
        )
    elif status >= 500 and title is not None:
        message = (
            f"GovAI failed with HTTP {status} '{title}' ({chars:,} characters sent to {model}). This usually "
            f"means the input is larger than the model's context window: send less, or use a model with a "
            f"larger window such as gpt-4.1."
        )
    else:
        message = detail
    return UpstreamError(status, message, body)


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _completion_from_obj(obj: Any) -> Completion:
    if isinstance(obj, str):
        return Completion(text=obj)
    if isinstance(obj, dict):
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0] or {}
            message = choice.get("message") or choice.get("delta") or {}
            text = message.get("content") if isinstance(message, dict) else None
            if text is None:
                text = choice.get("text", "")
            return Completion(
                text=text or "",
                finish_reason=choice.get("finish_reason"),
                usage=_usage(obj.get("usage")),
            )
        for key in ("content", "message", "response", "body", "text"):
            if isinstance(obj.get(key), str):
                return Completion(text=obj[key], usage=_usage(obj.get("usage")))
    return Completion(text=json.dumps(obj) if obj is not None else "")


def _delta_from_sse_data(data: str) -> Delta | None:
    obj = _parse_json(data)
    if isinstance(obj, str):
        return Delta(text=obj)
    if not isinstance(obj, dict):
        return None
    if "error" in obj and "choices" not in obj:
        raise UpstreamError(502, _error_message(obj, "GovAI stream error"), obj)
    choices = obj.get("choices") or []
    delta = Delta(usage=_usage(obj.get("usage")))
    if choices:
        choice = choices[0] or {}
        part = choice.get("delta") or choice.get("message") or {}
        if isinstance(part, dict) and isinstance(part.get("content"), str):
            delta.text = part["content"]
        elif isinstance(choice.get("text"), str):
            delta.text = choice["text"]
        delta.finish_reason = choice.get("finish_reason")
    elif not delta.usage:
        c = _completion_from_obj(obj)
        delta.text = c.text
    return delta


def _parse_sse_body(text: str) -> Completion:
    out = Completion()
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        d = _delta_from_sse_data(data)
        if d:
            out.text += d.text
            out.finish_reason = d.finish_reason or out.finish_reason
            out.usage = d.usage or out.usage
    return out


class GovAIClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.govai_base_url,
            timeout=httpx.Timeout(settings.request_timeout, connect=30.0),
            transport=transport,
            verify=ssl_context(settings.ssl_trust, settings.ssl_ca_bundle),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, token: str, stream: bool) -> dict[str, str]:
        if not token:
            raise UpstreamError(401, "No GovAI API key: set GOVAI_API_KEY or send one as the client API key.")
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "text/event-stream" if stream else "application/json",
            "Content-Type": "application/json",
        }

    def _log_request(self, payload: dict[str, Any]) -> None:
        messages = payload.get("messages", [])
        log.info(
            "-> GovAI model=%s messages=%d chars=%d stream=%s",
            payload.get("model"),
            len(messages),
            sum(len(m.get("content", "")) for m in messages),
            payload.get("stream", False),
        )
        if self.settings.log_bodies and messages:
            # The system prompt is large and the same on every turn; the last
            # message is what changes, so log that one in full.
            last = messages[-1]
            log.info("-> GovAI last message (%s):\n%s", last.get("role"), _clip(last.get("content", "")))

    def _log_reply(self, started: float, text: str, finish: str | None, usage: dict[str, int] | None, outcome: str = "ok") -> None:
        tokens = f" tokens={usage['prompt_tokens']}+{usage['completion_tokens']}" if usage else ""
        log.info(
            "<- GovAI %s in %.1fs chars=%d finish=%s%s",
            outcome, time.monotonic() - started, len(text), finish or "-", tokens,
        )
        if self.settings.log_bodies and text:
            log.info("<- GovAI reply:\n%s", _clip(text))

    async def complete(self, req: ChatRequest, token: str, stats: "StreamStats | None" = None) -> Completion:
        """The whole reply as one Completion.

        Built on stream(): with UPSTREAM_STREAM on (the default) the request is
        streamed from GovAI even though the client wants one JSON reply. GovAI's
        gateway drops a request that sends no bytes for about 30 seconds, so a
        non-streamed request fails whenever the whole answer takes longer than
        that; streamed, only the first token has to arrive in time.
        """
        out = Completion()
        async for d in self.stream(req, token, stats):
            out.text += d.text
            out.finish_reason = d.finish_reason or out.finish_reason
            out.usage = d.usage or out.usage
        return out

    async def stream(self, req: ChatRequest, token: str, stats: "StreamStats | None" = None) -> AsyncIterator[Delta]:
        """Yields deltas from GovAI; logs a one-line summary when the stream
        ends, fails, or is closed early (client disconnected). If `stats` is
        given it is filled in when the stream ends, for usage recording.

        If GOVAI_TIMEOUT_FALLBACK_MODEL is set and GovAI times out before
        sending anything (HTTP 504/524), the request is retried once with that
        model; stats.model says which model actually answered."""
        stats = stats if stats is not None else StreamStats()
        fallback = self.settings.timeout_fallback_model
        models = [req.model] + ([fallback] if fallback and fallback != req.model else [])
        for i, model in enumerate(models):
            attempt = req if model == req.model else ChatRequest(model, req.messages, dict(req.params))
            yielded = False
            try:
                async for delta in self._stream_once(attempt, token, stats):
                    yielded = True
                    yield delta
                stats.model = model
                return
            except UpstreamError as exc:
                if not yielded and exc.status in TIMEOUT_STATUSES and i + 1 < len(models):
                    log.warning("GovAI model %s timed out before replying (HTTP %s); retrying with %s "
                                "(GOVAI_TIMEOUT_FALLBACK_MODEL)", model, exc.status, models[i + 1])
                    stats.status = 200
                    continue
                stats.model = model
                raise

    async def _stream_once(self, req: ChatRequest, token: str, stats: "StreamStats") -> AsyncIterator[Delta]:
        if not self.settings.upstream_stream:
            try:
                result = await self._complete_once(req, token)
            except UpstreamError as exc:
                stats.status = exc.status
                raise
            stats.finish_reason, stats.usage = result.finish_reason, result.usage
            yield Delta(text=result.text, finish_reason=result.finish_reason, usage=result.usage)
            return
        payload = req.payload(stream=True)
        self._log_request(payload)
        started = time.monotonic()
        text, finish, usage, outcome = "", None, None, "cancelled (client disconnected)"
        raw = self._stream_raw(payload, token, started)
        try:
            async for delta in raw:
                text += delta.text
                finish = delta.finish_reason or finish
                usage = delta.usage or usage
                yield delta
            outcome = "ok"
        except UpstreamError as exc:
            outcome = f"HTTP {exc.status}: {exc.message[:300]}"
            stats.status = exc.status
            raise
        finally:
            # Closing the raw generator closes the HTTP stream to GovAI right
            # away, so a cancelled request stops using GovAI capacity.
            await raw.aclose()
            stats.finish_reason, stats.usage = finish, usage
            self._log_reply(started, text, finish, usage, outcome)

    async def _complete_once(self, req: ChatRequest, token: str) -> Completion:
        """One non-streamed request (only used with UPSTREAM_STREAM=false)."""
        payload = req.payload(stream=False)
        self._log_request(payload)
        started = time.monotonic()
        try:
            resp = await self._client.post("/chat/completions", json=payload, headers=self._headers(token, False))
        except httpx.HTTPError as exc:
            self._log_reply(started, "", None, None, f"failed ({exc.__class__.__name__})")
            raise UpstreamError(502, f"Could not reach GovAI: {exc}") from exc
        text = resp.text
        if resp.status_code >= 400:
            err = upstream_error(resp.status_code, text, payload, started)
            self._log_reply(started, "", None, None, f"HTTP {err.status}: {err.message[:300]}")
            raise err
        if text.lstrip().startswith("data:"):
            result = _parse_sse_body(text)
        else:
            result = _completion_from_obj(_parse_json(text))
        self._log_reply(started, result.text, result.finish_reason, result.usage)
        return result

    async def _stream_raw(self, payload: dict[str, Any], token: str, started: float) -> AsyncIterator[Delta]:
        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=payload, headers=self._headers(token, True)
            ) as resp:
                if resp.status_code >= 400:
                    raise upstream_error(resp.status_code, (await resp.aread()).decode("utf-8", "replace"),
                                         payload, started)
                ctype = resp.headers.get("content-type", "")
                if "event-stream" not in ctype:
                    # Not SSE: could still be SSE without the header, JSON, or plain text.
                    text = (await resp.aread()).decode("utf-8", "replace")
                    if text.lstrip().startswith("data:"):
                        r = _parse_sse_body(text)
                    else:
                        r = _completion_from_obj(_parse_json(text))
                    yield Delta(text=r.text, finish_reason=r.finish_reason, usage=r.usage)
                    return
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    delta = _delta_from_sse_data(data)
                    if delta and (delta.text or delta.finish_reason or delta.usage):
                        yield delta
        except httpx.HTTPError as exc:
            raise UpstreamError(502, f"GovAI connection error: {exc}") from exc
