import json

AUTH = {"Authorization": "Bearer anything"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]


def sse_chunks(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def test_models(client):
    r = client.get("/v1/models", headers=AUTH)
    # GovAI models first, then the local AI server's own models.
    assert [m["id"] for m in r.json()["data"]] == ["gpt-4o", "gpt-4o-mini", "qwen3-coder"]


def test_models_when_local_ai_is_down(client, local_ai):
    local_ai.down = True
    r = client.get("/v1/models", headers=AUTH)
    assert [m["id"] for m in r.json()["data"]] == ["gpt-4o", "gpt-4o-mini"]


def test_content_arrays_are_flattened_and_params_sanitized(client, govai):
    r = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "developer", "content": [{"type": "text", "text": "Be brief."}]},
                {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "image_url", "image_url": {"url": "data:..."}}]},
            ],
            "stop": ["END", "STOP"],
            "max_tokens": 100000,
            "stream_options": {"include_usage": True},
            "parallel_tool_calls": False,
            "n": 1,
        },
    )
    assert r.status_code == 200, r.text
    sent = govai.last
    assert sent["model"] == "gpt-4o-mini"
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}
    assert sent["messages"][1]["content"].startswith("Hi\n[image omitted")
    assert sent["stop"] == "END"
    assert sent["max_completion_tokens"] == 16384
    assert r.json()["choices"][0]["message"]["content"] == "Hello from GovAI."
    assert sent["stream"] is True  # streamed from GovAI even for a non-streamed client request
    assert r.json()["usage"]["prompt_tokens"] > 0  # estimated: GovAI's streams carry no usage


def test_non_govai_model_goes_to_local_ai(client, govai, local_ai):
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "qwen3-coder", "messages": [{"role": "user", "content": "hi"}]})
    assert r.json()["choices"][0]["message"]["content"] == "Local answer."
    assert govai.requests == []
    assert str(local_ai.last.url) == "http://127.0.0.1:8080/v1/chat/completions"


def test_tool_call_round_trip(client, govai):
    govai.reply('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Ottawa"}}\n</tool_call>')
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Weather in Ottawa?"}], "tools": TOOLS})
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Ottawa"}
    assert "get_weather" in govai.last["messages"][0]["content"]  # tools described in system prompt

    # Second turn: history with tool_calls + tool result must become plain text.
    govai.reply("It is sunny in Ottawa.")
    r = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={
            "model": "gpt-4o",
            "tools": TOOLS,
            "messages": [
                {"role": "user", "content": "Weather in Ottawa?"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "sunny, 21C"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    msgs = govai.last["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "<tool_call>" in msgs[2]["content"]
    assert 'name="get_weather"' in msgs[3]["content"] and "sunny, 21C" in msgs[3]["content"]
    assert r.json()["choices"][0]["message"]["content"] == "It is sunny in Ottawa."


def test_streaming_text(client, govai):
    govai.reply("Streaming works fine here.")
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": "hi"}]})
    chunks = sse_chunks(r)
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == "Streaming works fine here."
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] > 0
    assert r.text.rstrip().endswith("data: [DONE]")


def test_streaming_tool_call(client, govai):
    govai.reply('Looking it up.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Ottawa"}}</tool_call>')
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "hi"}]})
    chunks = sse_chunks(r)
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert text.strip() == "Looking it up."
    calls = [tc for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert calls[0]["function"]["name"] == "get_weather"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_streaming_when_upstream_ignores_stream_flag(client, govai):
    govai.stream_format = "json"
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in sse_chunks(r))
    assert text == "Hello from GovAI."


def test_upstream_error_is_passed_back(settings, govai):
    from fastapi.testclient import TestClient

    from govai_proxy.app import create_app

    settings.govai_api_key = "wrong"
    with TestClient(create_app(settings, transport=govai.transport())) as c:
        r = c.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 401
        assert r.json()["error"]["message"] == "Unauthenticated."
        r = c.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 401


def test_api_key_required(make_client, settings):
    settings.api_keys = ["local-key"]
    c = make_client()
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    assert c.post("/v1/chat/completions", json=body).status_code == 401
    assert c.post("/v1/chat/completions", headers=AUTH, json=body).status_code == 401
    assert c.post("/v1/chat/completions", headers={"Authorization": "Bearer local-key"}, json=body).status_code == 200
    assert c.post("/v1/chat/completions", headers={"X-API-KEY": "local-key"}, json=body).status_code == 200
    assert c.post("/v1/chat/completions?api_key=local-key", json=body).status_code == 200
    assert c.get("/v1/models").status_code == 401


def test_no_api_key_configured_refuses_everything(make_client, settings):
    settings.api_keys = []
    c = make_client()
    r = c.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 401


def test_missing_govai_key_is_a_clear_error(make_client, settings):
    settings.govai_api_key = ""
    r = make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 500
    assert "GOVAI_API_KEY" in r.json()["error"]["message"]
