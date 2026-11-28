import json

HEADERS = {"x-api-key": "anything", "anthropic-version": "2023-06-01"}

TOOLS = [
    {
        "name": "Bash",
        "description": "Run a shell command",
        "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
]


def sse_events(resp):
    events = []
    name = None
    for line in resp.text.splitlines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[6:])))
    return events


def test_simple_message(client, govai):
    r = client.post(
        "/v1/messages",
        headers=HEADERS,
        json={
            "model": "gpt-4o",
            "max_tokens": 64000,
            "system": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "thinking": {"type": "enabled", "budget_tokens": 1000},
            "metadata": {"user_id": "u"},
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["type"] == "message"
    assert data["content"] == [{"type": "text", "text": "Hello from GovAI."}]
    assert data["stop_reason"] == "end_turn"
    assert data["model"] == "gpt-4o"
    sent = govai.last
    assert sent["model"] == "gpt-4o"
    assert sent["messages"][0] == {"role": "system", "content": "You are helpful."}
    assert sent["max_completion_tokens"] == 16384


def test_tool_use_and_result_history(client, govai):
    govai.reply('I will list files.\n<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>')
    r = client.post("/v1/messages", headers=HEADERS, json={"model": "gpt-4o", "max_tokens": 100, "tools": TOOLS, "messages": [{"role": "user", "content": "list files"}]})
    data = r.json()
    assert data["stop_reason"] == "tool_use"
    assert data["content"][0] == {"type": "text", "text": "I will list files."}
    tool = data["content"][1]
    assert tool["type"] == "tool_use" and tool["name"] == "Bash" and tool["input"] == {"command": "ls"}
    assert tool["id"].startswith("toolu_")
    system = govai.last["messages"][0]["content"]
    assert '"name": "Bash"' in system and "web_search" not in system

    govai.reply("There are two files.")
    r = client.post(
        "/v1/messages",
        headers=HEADERS,
        json={
            "model": "gpt-4o",
            "max_tokens": 100,
            "tools": TOOLS,
            "messages": [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"}, *data["content"]]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool["id"], "content": [{"type": "text", "text": "a.py\nb.py"}]}, {"type": "text", "text": "what now?"}]},
            ],
        },
    )
    assert r.status_code == 200, r.text
    msgs = govai.last["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "hmm" not in msgs[2]["content"] and '"command": "ls"' in msgs[2]["content"]
    assert 'name="Bash"' in msgs[3]["content"] and "a.py\nb.py" in msgs[3]["content"] and "what now?" in msgs[3]["content"]


def test_streaming_text(client, govai):
    govai.reply("Streaming from GovAI.")
    r = client.post("/v1/messages", headers=HEADERS, json={"model": "gpt-4o", "max_tokens": 10, "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    events = sse_events(r)
    names = [n for n, _ in events]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    text = "".join(d["delta"]["text"] for n, d in events if n == "content_block_delta")
    assert text == "Streaming from GovAI."
    delta = next(d for n, d in events if n == "message_delta")
    assert delta["delta"]["stop_reason"] == "end_turn"


def test_streaming_tool_use(client, govai):
    govai.reply('Running it.<tool_call>{"name": "Bash", "arguments": {"command": "pwd"}}</tool_call>')
    r = client.post("/v1/messages", headers=HEADERS, json={"model": "gpt-4o", "max_tokens": 10, "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "hi"}]})
    events = sse_events(r)
    starts = [d["content_block"] for n, d in events if n == "content_block_start"]
    assert [b["type"] for b in starts] == ["text", "tool_use"]
    assert starts[1]["name"] == "Bash"
    js = "".join(d["delta"]["partial_json"] for n, d in events if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta")
    assert json.loads(js) == {"command": "pwd"}
    assert next(d for n, d in events if n == "message_delta")["delta"]["stop_reason"] == "tool_use"
    stops = [d["index"] for n, d in events if n == "content_block_stop"]
    assert stops == [0, 1]


def test_count_tokens(client):
    r = client.post("/v1/messages/count_tokens", headers=HEADERS, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "x" * 400}]})
    assert r.json()["input_tokens"] >= 100


def test_error_shape(settings, govai):
    from fastapi.testclient import TestClient

    from govai_proxy.app import create_app

    settings.govai_api_key = "wrong"
    with TestClient(create_app(settings, transport=govai.transport())) as c:
        r = c.post("/v1/messages", headers=HEADERS, json={"model": "gpt-4o", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 401
        assert r.json() == {"type": "error", "error": {"type": "authentication_error", "message": "Unauthenticated."}}


def test_anthropic_models_format(client):
    r = client.get("/v1/models", headers=HEADERS)
    assert r.json()["data"][0]["type"] == "model"
