"""OpenAI-compatible front end: POST /v1/chat/completions, GET /v1/models."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .common import (
    FILE_PLACEHOLDER,
    IMAGE_PLACEHOLDER,
    closing,
    dumps,
    estimate_tokens,
    log_request,
    messages_chars,
    prime,
    request_info,
    resolve_token,
)
from .tools import (
    ToolCall,
    ToolSpec,
    ToolStreamFilter,
    new_id,
    parse_tool_calls,
    render_tool_call,
    render_tool_result,
    render_tools_prompt,
)
from .upstream import ChatRequest, Delta, StreamStats, UpstreamError, build_params, normalize_messages, resolve_model

router = APIRouter()


def openai_error(status: int, message: str) -> JSONResponse:
    err_type = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 422: "invalid_request_error", 429: "rate_limit_error"}.get(
        status, "invalid_request_error" if 400 <= status < 500 else "api_error"
    )
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type, "param": None, "code": None}})


# ---------------------------------------------------------------- conversion


def flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text") or (ptype is None and "text" in part):
                    parts.append(str(part.get("text", "")))
                elif ptype in ("image_url", "input_image", "image"):
                    parts.append(IMAGE_PLACEHOLDER)
                elif ptype in ("file", "input_file", "input_audio"):
                    parts.append(FILE_PLACEHOLDER)
                elif ptype == "refusal":
                    parts.append(str(part.get("refusal", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def parse_tools(body: dict[str, Any]) -> list[ToolSpec]:
    specs: list[ToolSpec] = []
    for tool in body.get("tools") or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            specs.append(ToolSpec(fn["name"], fn.get("description", "") or "", fn.get("parameters") or {}))
    for fn in body.get("functions") or []:  # legacy function calling
        if isinstance(fn, dict) and fn.get("name"):
            specs.append(ToolSpec(fn["name"], fn.get("description", "") or "", fn.get("parameters") or {}))
    return specs


def parse_tool_choice(body: dict[str, Any]) -> Any:
    choice = body.get("tool_choice", body.get("function_call", "auto"))
    if isinstance(choice, dict):
        fn = choice.get("function") if isinstance(choice.get("function"), dict) else choice
        return {"name": fn.get("name")} if fn.get("name") else "auto"
    return choice or "auto"


def convert_messages(body: dict[str, Any], tools: list[ToolSpec], tool_choice: Any, system_prefix: str = "") -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    call_names: dict[str, str] = {}
    for msg in body.get("messages") or []:
        role = msg.get("role")
        text = flatten_content(msg.get("content"))
        if role in ("system", "developer"):
            out.append({"role": "system", "content": text})
        elif role == "assistant":
            pieces = [text] if text else []
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                if call.get("id"):
                    call_names[call["id"]] = fn.get("name", "")
                pieces.append(render_tool_call(fn.get("name", ""), fn.get("arguments", "{}")))
            if msg.get("function_call"):
                fc = msg["function_call"]
                pieces.append(render_tool_call(fc.get("name", ""), fc.get("arguments", "{}")))
            out.append({"role": "assistant", "content": "\n".join(pieces)})
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            out.append({"role": "user", "content": render_tool_result(call_id, call_names.get(call_id or "") or msg.get("name"), text)})
        elif role == "function":
            out.append({"role": "user", "content": render_tool_result(None, msg.get("name"), text)})
        else:
            out.append({"role": "user", "content": text})

    if tools and tool_choice != "none":
        out.insert(0, {"role": "system", "content": render_tools_prompt(tools, tool_choice)})
    return normalize_messages(out, system_prefix)


def build_request(body: dict[str, Any], settings) -> tuple[ChatRequest, bool]:
    tools = parse_tools(body)
    choice = parse_tool_choice(body)
    messages = convert_messages(body, tools, choice, settings.system_prefix)
    params = build_params(
        settings,
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        max_tokens=body.get("max_completion_tokens", body.get("max_tokens")),
        stop=body.get("stop"),
        presence_penalty=body.get("presence_penalty"),
        frequency_penalty=body.get("frequency_penalty"),
        user=body.get("user"),
    )
    req = ChatRequest(model=resolve_model(body.get("model"), settings), messages=messages, params=params)
    return req, bool(tools) and choice != "none"


def tool_calls_json(calls: list[ToolCall]) -> list[dict[str, Any]]:
    return [
        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
        for c in calls
    ]


def usage_block(usage: dict[str, int] | None, prompt_text: str, completion_text: str) -> dict[str, int]:
    prompt = (usage or {}).get("prompt_tokens") or estimate_tokens(prompt_text)
    completion = (usage or {}).get("completion_tokens") or estimate_tokens(completion_text)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


# ---------------------------------------------------------------- routes


@router.get("/v1/models")
@router.get("/models")
async def list_models(request: Request):
    now = int(time.time())
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for b in request.app.state.runtime.backends:
        # Listed models first; an OpenAI-compatible endpoint that lists none
        # (the default, typically) is asked for its own list.
        entries = [{"id": m} for m in b.endpoint.models]
        if not entries and b.kind == "openai":
            entries = await b.client.list_models()
        for m in entries:
            if m["id"] not in seen:
                seen.add(m["id"])
                models.append({"id": m["id"], "object": "model", "created": m.get("created", now),
                               "owned_by": m.get("owned_by", b.name)})
    if request.headers.get("anthropic-version"):
        data = [{"type": "model", "id": m["id"], "display_name": m["id"], "created_at": "2024-01-01T00:00:00Z"} for m in models]
        return {"data": data, "has_more": False, "first_id": data[0]["id"] if data else None, "last_id": data[-1]["id"] if data else None}
    return {"object": "list", "data": models}


@router.get("/v1/models/{model_id:path}")
async def get_model(model_id: str, request: Request):
    if request.headers.get("anthropic-version"):
        return {"type": "model", "id": model_id, "display_name": model_id, "created_at": "2024-01-01T00:00:00Z"}
    return {"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "govai"}


@router.post("/v1/chat/completions")
@router.post("/chat/completions")
async def chat_completions(request: Request):
    runtime = request.app.state.runtime
    recorder = request.app.state.recorder
    raw = await request.body()
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    info = request_info(request, "chat/completions", body)

    # Routing: the endpoint that lists the model, else the default endpoint.
    # GovAI-kind endpoints are translated here; OpenAI-compatible ones (and
    # bodies this proxy cannot parse) are passed through untouched.
    backend = runtime.route(info.model if isinstance(body, dict) else None)
    if backend is None:
        return openai_error(404, f"No endpoint serves model {info.model!r} and no default endpoint is configured.")
    info.route = backend.name
    log_request(info, body, raw, runtime.settings)
    if backend.kind != "govai" or not isinstance(body, dict):
        return await backend.client.forward(request, "chat/completions", raw, info, recorder)
    settings, client = backend.settings, backend.client
    if not body.get("messages"):
        return openai_error(400, "'messages' is required.")

    def failed(exc: UpstreamError) -> JSONResponse:
        recorder.record(info, status=exc.status, model=info.model, usage=None, finish_reason=None, streamed=info.stream)
        return openai_error(exc.status, exc.message)

    try:
        token = resolve_token(request, settings)
        req, tools_on = build_request(body, settings)
    except UpstreamError as exc:
        return failed(exc)

    model_name = body.get("model") or req.model
    created = int(time.time())
    completion_id = new_id("chatcmpl-")
    prompt_text = messages_chars(req.messages)

    if not body.get("stream"):
        try:
            stats = StreamStats()
            result = await client.complete(req, token, stats)
        except UpstreamError as exc:
            return failed(exc)
        text, calls = parse_tool_calls(result.text) if tools_on else (result.text, [])
        message: dict[str, Any] = {"role": "assistant", "content": text if (text or not calls) else None}
        if calls:
            message["tool_calls"] = tool_calls_json(calls)
        finish = "tool_calls" if calls else (result.finish_reason or "stop")
        recorder.record(info, status=200, model=stats.model or info.model, usage=result.usage, finish_reason=finish, streamed=False)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
            "usage": usage_block(result.usage, prompt_text, result.text),
        }

    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    stats = StreamStats()
    try:
        first, gen = await prime(client.stream(req, token, stats))
    except UpstreamError as exc:
        return failed(exc)

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
        }
        return f"data: {dumps(payload)}\n\n"

    async def events() -> AsyncIterator[str]:
        nonlocal tool_calls_made
        filt = ToolStreamFilter() if tools_on else None
        full_text = ""
        finish_reason: str | None = None
        usage: dict[str, int] | None = None
        yield chunk({"role": "assistant", "content": ""})

        async def all_deltas() -> AsyncIterator[Delta]:
            if first is not None:
                yield first
            async for d in gen:
                yield d

        try:
            async for d in all_deltas():
                if d.usage:
                    usage = d.usage
                if d.finish_reason:
                    finish_reason = d.finish_reason
                if not d.text:
                    continue
                full_text += d.text
                visible = filt.feed(d.text) if filt else d.text
                if visible:
                    yield chunk({"content": visible})
        except UpstreamError as exc:
            yield f"data: {dumps({'error': {'message': exc.message, 'type': 'api_error', 'code': exc.status}})}\n\n"
            yield "data: [DONE]\n\n"
            return

        calls: list[ToolCall] = []
        if filt:
            rest, calls = filt.finish()
            if rest:
                yield chunk({"content": rest})
        tool_calls_made = bool(calls)
        for i, call in enumerate(tool_calls_json(calls)):
            yield chunk({"tool_calls": [{"index": i, **call}]})
        yield chunk({}, "tool_calls" if calls else (finish_reason or "stop"))
        if include_usage:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": usage_block(usage, prompt_text, full_text),
            }
            yield f"data: {dumps(payload)}\n\n"
        yield "data: [DONE]\n\n"

    tool_calls_made = False

    def done() -> None:
        finish = "tool_calls" if tool_calls_made else stats.finish_reason
        recorder.record(info, status=stats.status, model=stats.model or info.model, usage=stats.usage, finish_reason=finish, streamed=True)

    return StreamingResponse(
        closing(events(), gen, on_close=done),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
