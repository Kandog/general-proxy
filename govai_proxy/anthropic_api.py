"""Anthropic-compatible front end: POST /v1/messages, POST /v1/messages/count_tokens."""

from __future__ import annotations

import json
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

_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    529: "overloaded_error",
}


def anthropic_error(status: int, message: str) -> JSONResponse:
    err_type = _ERROR_TYPES.get(status, "invalid_request_error" if 400 <= status < 500 else "api_error")
    return JSONResponse(status_code=status, content={"type": "error", "error": {"type": err_type, "message": message}})


# ---------------------------------------------------------------- conversion


def _block_text(block: Any) -> str:
    """Text of a content block that is not a tool block."""
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    btype = block.get("type")
    if btype == "text":
        return block.get("text", "")
    if btype == "image":
        return IMAGE_PLACEHOLDER
    if btype == "document":
        source = block.get("source") or {}
        if source.get("type") == "text" and isinstance(source.get("data"), str):
            title = block.get("title")
            return f"<document{f' title={json.dumps(title)}' if title else ''}>\n{source['data']}\n</document>"
        if source.get("type") == "content":
            return "\n".join(_block_text(b) for b in source.get("content") or [])
        return FILE_PLACEHOLDER
    if btype == "search_result":
        inner = "\n".join(_block_text(b) for b in block.get("content") or [])
        return f"<search_result title={json.dumps(block.get('title', ''))} source={json.dumps(block.get('source', ''))}>\n{inner}\n</search_result>"
    # thinking, redacted_thinking, server tool blocks, etc. are dropped.
    return ""


def flatten_blocks(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(t for t in (_block_text(b) for b in content) if t)
    return str(content)


def parse_tools(body: dict[str, Any]) -> list[ToolSpec]:
    specs = []
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        # Server-side tools (web_search, code_execution, ...) have a "type" and
        # no input_schema; GovAI cannot run them, so they are left out.
        if "input_schema" not in tool and tool.get("type") not in (None, "custom"):
            continue
        specs.append(ToolSpec(tool["name"], tool.get("description", "") or "", tool.get("input_schema") or {}))
    return specs


def parse_tool_choice(body: dict[str, Any]) -> Any:
    choice = body.get("tool_choice") or {}
    ctype = choice.get("type", "auto") if isinstance(choice, dict) else "auto"
    if ctype == "tool" and choice.get("name"):
        return {"name": choice["name"]}
    if ctype == "any":
        return "required"
    if ctype == "none":
        return "none"
    return "auto"


def convert_messages(body: dict[str, Any], tools: list[ToolSpec], choice: Any, system_prefix: str = "") -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    system = flatten_blocks(body.get("system"))
    if tools and choice != "none":
        system = (system + "\n\n" if system else "") + render_tools_prompt(tools, choice)
    if system:
        out.append({"role": "system", "content": system})

    call_names: dict[str, str] = {}
    for msg in body.get("messages") or []:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        pieces: list[str] = []
        for block in content or []:
            btype = block.get("type") if isinstance(block, dict) else None
            if btype == "tool_use":
                call_names[block.get("id", "")] = block.get("name", "")
                pieces.append(render_tool_call(block.get("name", ""), block.get("input") or {}))
            elif btype == "tool_result":
                call_id = block.get("tool_use_id")
                pieces.append(
                    render_tool_result(
                        call_id,
                        call_names.get(call_id or ""),
                        flatten_blocks(block.get("content")),
                        bool(block.get("is_error")),
                    )
                )
            else:
                text = _block_text(block)
                if text:
                    pieces.append(text)
        out.append({"role": role, "content": "\n".join(pieces)})
    return normalize_messages(out, system_prefix)


def build_request(body: dict[str, Any], settings) -> tuple[ChatRequest, bool]:
    tools = parse_tools(body)
    choice = parse_tool_choice(body)
    messages = convert_messages(body, tools, choice, settings.system_prefix)
    params = build_params(
        settings,
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        max_tokens=body.get("max_tokens"),
        stop=body.get("stop_sequences"),
    )
    req = ChatRequest(model=resolve_model(body.get("model"), settings), messages=messages, params=params)
    return req, bool(tools) and choice != "none"


def stop_reason(calls: list[ToolCall], finish: str | None) -> str:
    if calls:
        return "tool_use"
    if finish == "length":
        return "max_tokens"
    return "end_turn"


def usage_block(usage: dict[str, int] | None, prompt_text: str, completion_text: str) -> dict[str, int]:
    return {
        "input_tokens": (usage or {}).get("prompt_tokens") or estimate_tokens(prompt_text),
        "output_tokens": (usage or {}).get("completion_tokens") or estimate_tokens(completion_text),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def tool_use_block(call: ToolCall) -> dict[str, Any]:
    return {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}


# ---------------------------------------------------------------- routes


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    try:
        body = await request.json()
    except ValueError:
        return anthropic_error(400, "Request body must be JSON.")
    runtime = request.app.state.runtime
    backend = runtime.route(body.get("model") if isinstance(body, dict) else None)
    req, _ = build_request(body, backend.settings if backend else runtime.settings)
    return {"input_tokens": estimate_tokens(messages_chars(req.messages))}


@router.post("/v1/messages")
async def messages(request: Request):
    runtime = request.app.state.runtime
    recorder = request.app.state.recorder
    raw = await request.body()
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    info = request_info(request, "messages", body)

    # Routing: the endpoint that lists the model, else the default endpoint.
    # GovAI-kind endpoints are translated here; OpenAI-compatible ones get the
    # request on their own /v1/messages untouched.
    backend = runtime.route(info.model if isinstance(body, dict) else None)
    if backend is None:
        return anthropic_error(404, f"No endpoint serves model {info.model!r} and no default endpoint is configured.")
    info.route = backend.name
    log_request(info, body, raw, runtime.settings)
    if backend.kind != "govai" or not isinstance(body, dict):
        return await backend.client.forward(request, "messages", raw, info, recorder)
    settings, client = backend.settings, backend.client
    if not body.get("messages"):
        return anthropic_error(400, "messages: field required")

    def failed(exc: UpstreamError) -> JSONResponse:
        recorder.record(info, status=exc.status, model=info.model, usage=None, finish_reason=None, streamed=info.stream)
        return anthropic_error(exc.status, exc.message)

    try:
        token = resolve_token(request, settings)
        req, tools_on = build_request(body, settings)
    except UpstreamError as exc:
        return failed(exc)

    model_name = body.get("model") or req.model
    msg_id = new_id("msg_")
    prompt_text = messages_chars(req.messages)

    if not body.get("stream"):
        try:
            stats = StreamStats()
            result = await client.complete(req, token, stats)
        except UpstreamError as exc:
            return failed(exc)
        text, calls = parse_tool_calls(result.text, "toolu_") if tools_on else (result.text, [])
        recorder.record(info, status=200, model=stats.model or info.model, usage=result.usage,
                        finish_reason=stop_reason(calls, result.finish_reason), streamed=False)
        content: list[dict[str, Any]] = []
        if text or not calls:
            content.append({"type": "text", "text": text})
        content += [tool_use_block(c) for c in calls]
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": content,
            "stop_reason": stop_reason(calls, result.finish_reason),
            "stop_sequence": None,
            "usage": usage_block(result.usage, prompt_text, result.text),
        }

    stats = StreamStats()
    try:
        first, gen = await prime(client.stream(req, token, stats))
    except UpstreamError as exc:
        return failed(exc)
    final_reason: list[str] = []

    def event(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {dumps(data)}\n\n"

    async def events() -> AsyncIterator[str]:
        input_tokens = estimate_tokens(prompt_text)
        yield event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
                },
            },
        )
        yield event("ping", {"type": "ping"})

        filt = ToolStreamFilter("toolu_") if tools_on else None
        index = 0
        text_open = False
        full_text = ""
        finish: str | None = None
        usage: dict[str, int] | None = None

        def text_delta(text: str) -> list[str]:
            nonlocal text_open
            out = []
            if not text_open:
                out.append(event("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}}))
                text_open = True
            out.append(event("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}}))
            return out

        async def all_deltas() -> AsyncIterator[Delta]:
            if first is not None:
                yield first
            async for d in gen:
                yield d

        try:
            async for d in all_deltas():
                usage = d.usage or usage
                finish = d.finish_reason or finish
                if not d.text:
                    continue
                full_text += d.text
                visible = filt.feed(d.text) if filt else d.text
                if visible:
                    for e in text_delta(visible):
                        yield e
        except UpstreamError as exc:
            yield event("error", {"type": "error", "error": {"type": "api_error", "message": exc.message}})
            return

        calls: list[ToolCall] = []
        if filt:
            rest, calls = filt.finish()
            if rest:
                for e in text_delta(rest):
                    yield e
        if not text_open and not calls:
            for e in text_delta(""):
                yield e
        if text_open:
            yield event("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1
        for call in calls:
            yield event(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": call.id, "name": call.name, "input": {}}},
            )
            yield event(
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": json.dumps(call.arguments, ensure_ascii=False)}},
            )
            yield event("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1

        u = usage_block(usage, prompt_text, full_text)
        final_reason.append(stop_reason(calls, finish))
        yield event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": final_reason[-1], "stop_sequence": None},
                "usage": {"input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"]},
            },
        )
        yield event("message_stop", {"type": "message_stop"})

    def done() -> None:
        reason = final_reason[-1] if final_reason else stats.finish_reason
        recorder.record(info, status=stats.status, model=stats.model or info.model, usage=stats.usage, finish_reason=reason, streamed=True)

    return StreamingResponse(
        closing(events(), gen, on_close=done),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
