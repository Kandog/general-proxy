"""Tool calling emulation.

GovAI's chat endpoint has no `tools` parameter, so tools are described to the
model in the system prompt and the model is asked to answer with

    <tool_call>
    {"name": "...", "arguments": {...}}
    </tool_call>

blocks, which are parsed back into OpenAI `tool_calls` / Anthropic `tool_use`.
Earlier tool calls and their results are written into the conversation as
text in the same format, so the model sees a consistent history.
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field
from typing import Any

OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"


@dataclass
class ToolSpec:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


def new_id(prefix: str) -> str:
    return f"{prefix}{secrets.token_hex(12)}"


def render_tools_prompt(tools: list[ToolSpec], choice: Any = "auto") -> str:
    """System-prompt section that teaches the model the tool-call format."""
    lines = [
        "# Tool use",
        "",
        "You have access to the tools listed below. Each is described by its name, what it does, "
        "and a JSON Schema for its arguments.",
        "",
        "<tools>",
    ]
    for tool in tools:
        lines.append(
            json.dumps(
                {"name": tool.name, "description": tool.description, "parameters": tool.parameters or {}},
                ensure_ascii=False,
            )
        )
    lines += [
        "</tools>",
        "",
        "To call a tool, write a block in exactly this format:",
        "",
        OPEN_TAG,
        '{"name": "<tool name>", "arguments": {<arguments as a JSON object>}}',
        CLOSE_TAG,
        "",
        "Rules:",
        "- The content between the tags must be a single valid JSON object with the keys \"name\" and "
        "\"arguments\". Escape newlines and quotes inside JSON strings properly.",
        "- Use only the tools listed above and follow their argument schemas exactly.",
        "- You may write a short explanation before the tool call. You may make several tool calls in "
        "one reply by writing several blocks one after another.",
        "- After your last tool call block, STOP. Do not write anything after it and never invent tool "
        "results: the results will be sent back to you in <tool_result> blocks in the next message.",
        "- Do not put tool call blocks inside code fences.",
        "- If no tool is needed, answer normally without any tool call block.",
    ]
    if choice == "required" or choice == "any":
        lines.append("- In this reply you MUST call at least one tool.")
    elif isinstance(choice, dict) and choice.get("name"):
        lines.append(f"- In this reply you MUST call the tool \"{choice['name']}\".")
    return "\n".join(lines)


def render_tool_call(name: str, arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            pass
    return f"{OPEN_TAG}\n{json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False)}\n{CLOSE_TAG}"


def render_tool_result(call_id: str | None, name: str | None, content: str, is_error: bool = False) -> str:
    attrs = ""
    if name:
        attrs += f' name="{name}"'
    if call_id:
        attrs += f' id="{call_id}"'
    if is_error:
        attrs += ' error="true"'
    return f"<tool_result{attrs}>\n{content}\n</tool_result>"


_FENCE_START = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?")
_FENCE_END = re.compile(r"\n?\s*```\s*$")
_TRAILING_FENCE_OPEN = re.compile(r"```[a-zA-Z0-9_-]*\s*$")


def _fix_escapes(text: str) -> str:
    """Double every backslash that does not start a valid JSON escape (e.g. "\\d"
    in a regex the model wrote without doubling it). Escapes are read in pairs,
    left to right, so a valid "\\\\" next to an invalid "\\s" stays valid."""
    return re.sub(r"\\(.)", lambda m: m.group(0) if m.group(1) in '"\\/bfnrtu' else "\\\\" + m.group(1),
                  text, flags=re.S)


def _loads_lenient(text: str) -> Any:
    """json.loads that accepts what models commonly get wrong in tool calls.

    - raw tabs and line breaks inside strings (code copied into "search" /
      "content" arguments): strict=False allows them;
    - backslashes that are not valid JSON escapes ("\\d", "\\s", "C:\\path"):
      doubled, so they reach the tool as written;
    - text after the object (a stray "}" or a sentence): ignored.
    Raises ValueError when none of that makes it parse.
    """
    decoder = json.JSONDecoder(strict=False)
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object")
    attempts = [text[start:], _fix_escapes(text[start:])]
    last: Exception | None = None
    for candidate in attempts:
        try:
            obj, _ = decoder.raw_decode(candidate)
            return obj
        except ValueError as exc:
            last = exc
    raise ValueError(str(last))


def _parse_call_body(body: str) -> tuple[str, dict[str, Any]] | None:
    body = _FENCE_END.sub("", _FENCE_START.sub("", body)).strip()
    obj: Any = None
    try:
        obj = _loads_lenient(body)
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name") or obj.get("function")
    if isinstance(name, dict):  # {"function": {"name":..., "arguments":...}}
        obj, name = name, name.get("name")
    if not isinstance(name, str) or not name:
        return None
    args: Any = None
    for key in ("arguments", "parameters", "input", "args"):
        if key in obj:
            args = obj[key]
            break
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = {"input": args}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        args = {"input": args}
    return name, args


def parse_tool_calls(text: str, id_prefix: str = "call_") -> tuple[str, list[ToolCall]]:
    """Split model output into (visible text, tool calls).

    Text before the first tool call is kept; anything after the last call is
    dropped (models sometimes go on to imagine the tool's result).
    """
    first = text.find(OPEN_TAG)
    if first == -1:
        return text, []
    calls: list[ToolCall] = []
    pos = first
    while True:
        start = text.find(OPEN_TAG, pos)
        if start == -1:
            break
        body_start = start + len(OPEN_TAG)
        end = text.find(CLOSE_TAG, body_start)
        next_open = text.find(OPEN_TAG, body_start)
        if end == -1 or (next_open != -1 and next_open < end):
            # Missing close tag: the body runs to the next open tag or the end.
            body_end = next_open if next_open != -1 else len(text)
            pos = body_end
        else:
            body_end = end
            pos = end + len(CLOSE_TAG)
        parsed = _parse_call_body(text[body_start:body_end])
        if parsed:
            calls.append(ToolCall(id=new_id(id_prefix), name=parsed[0], arguments=parsed[1]))
        if pos >= len(text):
            break
    if not calls:
        return text, []
    before = _TRAILING_FENCE_OPEN.sub("", text[:first]).rstrip()
    return before, calls


class ToolStreamFilter:
    """Streams plain text through while holding back tool call blocks.

    feed() returns text that is safe to show now. Once "<tool_call>" appears
    everything after it is buffered; finish() parses the buffer.
    """

    def __init__(self, id_prefix: str = "call_"):
        self.id_prefix = id_prefix
        self._pending = ""  # text not yet emitted (may be the start of OPEN_TAG)
        self._captured: str | None = None  # text from OPEN_TAG onwards

    @property
    def capturing(self) -> bool:
        return self._captured is not None

    def feed(self, chunk: str) -> str:
        if self._captured is not None:
            self._captured += chunk
            return ""
        self._pending += chunk
        idx = self._pending.find(OPEN_TAG)
        if idx != -1:
            out = self._pending[:idx]
            self._captured = self._pending[idx:]
            self._pending = ""
            return _TRAILING_FENCE_OPEN.sub("", out)
        # Hold back the longest suffix that could be the start of OPEN_TAG,
        # and a trailing code fence opener that might precede a tool call.
        hold = 0
        for n in range(min(len(OPEN_TAG) - 1, len(self._pending)), 0, -1):
            if OPEN_TAG.startswith(self._pending[-n:]):
                hold = n
                break
        fence = _TRAILING_FENCE_OPEN.search(self._pending)
        if fence and fence.start() >= len(self._pending) - 20:
            hold = max(hold, len(self._pending) - fence.start())
        out = self._pending[: len(self._pending) - hold]
        self._pending = self._pending[len(self._pending) - hold :]
        return out

    def finish(self) -> tuple[str, list[ToolCall]]:
        """Returns (remaining text to show, tool calls)."""
        if self._captured is None:
            rest, self._pending = self._pending, ""
            return rest, []
        _, calls = parse_tool_calls(self._captured, self.id_prefix)
        if calls:
            return "", calls
        # Looked like a tool call but wasn't parseable: show it as text.
        return self._pending + self._captured, []
