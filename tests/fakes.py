"""Fake local AI server (OpenAI-compatible, like LM Studio) and fake usage store."""

from __future__ import annotations

import json
from typing import Any

import httpx


class FakeLocalAI:
    def __init__(self, models=("qwen3-coder",)):
        self.models = list(models)
        self.requests: list[httpx.Request] = []
        self.down = False

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": m, "object": "model", "owned_by": "lmstudio"} for m in self.models]})
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            if body.get("stream"):
                chunks = [
                    {"id": "l1", "model": body["model"], "choices": [{"index": 0, "delta": {"content": "Local "}, "finish_reason": None}]},
                    {"id": "l1", "model": body["model"], "choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}]},
                ]
                if (body.get("stream_options") or {}).get("include_usage"):
                    chunks.append({"id": "l1", "model": body["model"], "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}})
                text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text)
            return httpx.Response(200, json={
                "id": "l1", "object": "chat.completion", "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Local answer."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
            })
        if path == "/v1/messages":
            body = json.loads(request.content)
            return httpx.Response(200, json={
                "id": "msg_l", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": "Local anthropic answer."}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 3},
            })
        if path == "/v1/embeddings":
            return httpx.Response(200, json={"object": "list", "data": [{"embedding": [0.1, 0.2]}]})
        return httpx.Response(404, json={"error": "not found"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


class FakeStore:
    """Records rows like usage.UsageStore.record()."""

    def __init__(self):
        self.rows: list[dict[str, Any]] = []
        self.down = False  # like UsageStore when Oracle is unreachable: record() returns False
        self.fail_after: int | None = None  # accept this many more rows, then go down

    def record(self, **row):
        if self.fail_after is not None:
            if self.fail_after <= 0:
                self.down = True
            self.fail_after -= 1
        if self.down:
            return False
        self.rows.append(row)
        return True
