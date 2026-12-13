"""A stand-in for GovAI's /chat/completions that enforces the documented request schema."""

from __future__ import annotations

import json
from typing import Any

import httpx

ALLOWED_KEYS = {
    "model", "messages", "temperature", "top_p", "n", "stream", "stop", "max_completion_tokens",
    "presence_penalty", "frequency_penalty", "logit_bias", "user",
}
ROLES = {"system", "user", "assistant", "tool"}


def validate(body: dict[str, Any]) -> list[str]:
    problems = []
    for key in body:
        if key not in ALLOWED_KEYS:
            problems.append(f"unexpected key {key}")
    if not isinstance(body.get("model"), str):
        problems.append("model must be a string")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        problems.append("messages must be a non-empty array")
    else:
        for i, m in enumerate(msgs):
            if m.get("role") not in ROLES:
                problems.append(f"messages.{i}.role invalid")
            if not isinstance(m.get("content"), str):
                problems.append(f"messages.{i}.content must be a string")
            if set(m) - {"role", "content", "name"}:
                problems.append(f"messages.{i} has unexpected keys")
    if "stop" in body and not isinstance(body["stop"], str):
        problems.append("stop must be a string")
    if "temperature" in body and not (0 <= body["temperature"] <= 2):
        problems.append("temperature out of range")
    return problems


class FakeGovAI:
    def __init__(self, token: str = "govai-secret"):
        self.token = token
        self.replies: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self.stream_format = "sse"  # or "json" (ignore stream flag)
        self.chunk_size = 7
        self.timeout_models: set[str] = set()
        self.context_error = False
        # Model catalogue (None = accept any name), like OpenAI behind GovAI.
        self.known_models: set[str] | None = None
        self.retired_models: set[str] = set()
        self.context_chars: dict[str, int] = {}  # model -> largest prompt it takes

    def reply(self, *texts: str) -> None:
        self.replies.extend(texts)

    @property
    def last(self) -> dict[str, Any]:
        return self.requests[-1]

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/chat/completions":
            return httpx.Response(404, json={"message": "not found"})
        if request.headers.get("authorization") != f"Bearer {self.token}":
            return httpx.Response(401, json={"message": "Unauthenticated."})
        body = json.loads(request.content)
        self.requests.append(body)
        problems = validate(body)
        if problems:
            return httpx.Response(422, json={"error": {"messages": problems}})
        model = body.get("model")
        if model in self.retired_models:
            return httpx.Response(500, json={"message": "OpenAI chat completion failed",
                                             "details": f"The model `{model}` has been deprecated, learn more here: https://platform.openai.com/docs/deprecations"})
        if self.known_models is not None and model not in self.known_models:
            return httpx.Response(500, json={"message": "OpenAI chat completion failed",
                                             "details": f"The model `{model}` does not exist or you do not have access to it."})
        chars = sum(len(m["content"]) for m in body["messages"])
        if model in self.context_chars and chars > self.context_chars[model]:
            return httpx.Response(500, headers={"content-type": "text/html"},
                                  text="<!DOCTYPE html><html><head><title>Server Error | GovAI</title></head></html>")
        if chars > 1000 and model in self.timeout_models:
            # What GovAI's gateway sends after ~30 s without a byte from a model that
            # is still thinking about a large prompt (small prompts answer fine).
            return httpx.Response(504, headers={"content-type": "text/html"},
                                  text="<!DOCTYPE html><html><head><title>govai.site | 504: Gateway time-out</title></head></html>")
        if self.context_error:
            # GovAI's web-app error page, as returned for a prompt beyond the model's context window.
            return httpx.Response(500, headers={"content-type": "text/html"},
                                  text='<!DOCTYPE html>\n<html lang="en" class="h-full"><head><title>Server Error | GovAI</title></head><body>...</body></html>')
        text = self.replies.pop(0) if self.replies else "Hello from GovAI."
        if body.get("stream") and self.stream_format == "sse":
            lines = []
            for i in range(0, len(text), self.chunk_size):
                piece = text[i : i + self.chunk_size]
                lines.append("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}))
            lines.append("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
            lines.append("data: [DONE]")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="\n\n".join(lines) + "\n\n")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
            },
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
