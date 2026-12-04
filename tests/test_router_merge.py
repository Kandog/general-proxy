"""Behaviour merged in from the Router proxy: model routing, local pass-through,
usage rows, client IP from IIS."""

import json

AUTH = {"Authorization": "Bearer anything"}
CHAT = {"messages": [{"role": "user", "content": "hello"}]}
IIS = {"X-Real-IP": "10.20.30.40"}  # what web.config's rewrite rule adds


def sse_text(resp):
    out = ""
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            obj = json.loads(line[6:])
            for ch in obj.get("choices", []):
                out += ch.get("delta", {}).get("content") or ""
    return out


# ------------------------------------------------------------------ routing


def test_govai_model_goes_to_govai_and_is_recorded(client, govai, local_ai, store):
    r = client.post("/v1/chat/completions", headers={**AUTH, **IIS}, json={"model": "gpt-4o", **CHAT})
    assert r.json()["choices"][0]["message"]["content"] == "Hello from GovAI."
    assert len(govai.requests) == 1 and local_ai.requests == []
    row = store.rows[-1]
    assert row["client_ip"] == "10.20.30.40"
    assert row["model"] == "gpt-4o" and row["endpoint"] == "chat/completions" and row["status"] == 200
    assert row["usage"] is None  # streamed from GovAI, which reports no usage on streams
    assert row["streamed"] is False  # the client asked for one JSON reply


def test_govai_stream_is_recorded_when_it_ends(client, govai, store):
    govai.reply("Streamed GovAI reply.")
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, **CHAT})
    assert sse_text(r) == "Streamed GovAI reply."
    row = store.rows[-1]
    assert row["streamed"] is True and row["finish_reason"] == "stop" and row["model"] == "gpt-4o"


def test_local_model_passthrough_unchanged_body_and_usage(client, govai, local_ai, store):
    body = {"model": "qwen3-coder", "temperature": 0.2, "tools": [{"type": "function", "function": {"name": "x"}}], **CHAT}
    r = client.post("/v1/chat/completions", headers={**AUTH, **IIS}, json=body)
    assert r.status_code == 200
    assert govai.requests == []
    sent = local_ai.last
    assert json.loads(sent.content) == body  # passed through untouched (native tools for local models)
    assert "authorization" not in sent.headers  # the client's proxy key is not forwarded
    row = store.rows[-1]
    assert row["client_ip"] == "10.20.30.40" and row["model"] == "qwen3-coder"
    assert row["usage"]["total_tokens"] == 9


def test_local_stream_usage_recorded(client, local_ai, store):
    r = client.post("/v1/chat/completions", headers=AUTH,
                    json={"model": "qwen3-coder", "stream": True, "stream_options": {"include_usage": True}, **CHAT})
    assert sse_text(r) == "Local answer."
    row = store.rows[-1]
    assert row["streamed"] is True and row["usage"]["total_tokens"] == 9 and row["finish_reason"] == "stop"


def test_local_anthropic_messages_passthrough(client, local_ai, store):
    r = client.post("/v1/messages", headers={"x-api-key": "anything", "anthropic-version": "2023-06-01"},
                    json={"model": "qwen3-coder", "max_tokens": 50, **CHAT})
    assert r.json()["content"][0]["text"] == "Local anthropic answer."
    assert local_ai.last.url.path == "/v1/messages"
    assert "x-api-key" not in local_ai.last.headers
    assert store.rows[-1]["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}


def test_other_v1_paths_go_to_local(client, local_ai, store):
    r = client.post("/v1/embeddings?api_key=anything&dims=2", json={"model": "nomic", "input": "x"})
    assert r.json()["data"][0]["embedding"] == [0.1, 0.2]
    assert str(local_ai.last.url) == "http://127.0.0.1:8080/v1/embeddings?dims=2"  # api_key stripped
    assert store.rows == []  # embeddings are not chat usage


def test_path_traversal_is_contained(client, local_ai):
    client.get("/v1/%2e%2e/admin", headers=AUTH)
    assert local_ai.last.url.path.startswith("/v1/")


def test_local_key_is_added_when_configured(make_client, settings, local_ai):
    settings.local_api_key = "lm-key"
    make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "qwen3-coder", **CHAT})
    assert local_ai.last.headers["authorization"] == "Bearer lm-key"


def test_local_ai_down_gives_502(client, local_ai):
    local_ai.down = True
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "qwen3-coder", **CHAT})
    assert r.status_code == 502
    assert "AI server unavailable at http://127.0.0.1:8080/v1" in r.json()["error"]["message"]


def test_govai_error_not_recorded_by_default(make_client, settings, store):
    settings.govai_api_key = "wrong"
    c = make_client()
    assert c.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **CHAT}).status_code == 401
    assert store.rows == []


def test_govai_error_recorded_with_record_non_2xx(make_client, settings, store):
    settings.govai_api_key = "wrong"
    settings.record_non_2xx = True
    make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **CHAT})
    assert store.rows[-1]["status"] == 401


# ------------------------------------------------------------------ client IP


def test_x_real_ip_trusted_only_from_iis(make_client, store):
    c = make_client(client=("203.0.113.9", 4444))  # a direct caller, not IIS
    c.post("/v1/chat/completions", headers={**AUTH, **IIS}, json={"model": "gpt-4o", **CHAT})
    assert store.rows[-1]["client_ip"] == "203.0.113.9"  # its own address, not the header it sent


def test_spoofed_forwarding_headers_ignored(client, store):
    client.post("/v1/chat/completions", headers={**AUTH, "X-Forwarded-For": "6.6.6.6"}, json={"model": "gpt-4o", **CHAT})
    assert store.rows[-1]["client_ip"] == "unknown"


def test_x_real_ip_with_port_and_ipv6(client, store):
    client.post("/v1/chat/completions", headers={**AUTH, "X-Real-IP": "[2001:db8::7]:5555"}, json={"model": "gpt-4o", **CHAT})
    assert store.rows[-1]["client_ip"] == "2001:db8::7"


# ------------------------------------------------------------------ misc


def test_body_too_large(make_client, settings):
    settings.max_content_length = 100
    r = make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "x" * 500}]})
    assert r.status_code == 413


def test_health_needs_no_key(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_oracle_insert_for_govai_row():
    """The real UsageStore builds a complete INSERT for a GovAI usage row (database call faked)."""
    from govai_proxy.usage import UsageStore

    store = UsageStore(dsn="dbhost:1521/ORCL", user="app", password="pw")
    calls = []
    store._run = lambda sql, params=None, **kw: calls.append((sql, params)) or 1
    assert store.record(client_ip="10.1.2.3", method="POST", endpoint="chat/completions", status=200,
                        model="gpt-5", usage={"prompt_tokens": 132, "completion_tokens": 76},
                        latency_ms=1822.0, finish_reason="stop", streamed=True)
    sql, params = calls[0]
    assert sql.startswith("INSERT INTO AI_REQUEST_USAGE (ts_epoch, ts_local, client_ip")
    assert params["client_ip"] == "10.1.2.3" and params["model"] == "gpt-5"
    assert (params["prompt_tokens"], params["completion_tokens"], params["total_tokens"]) == (132, 76, 208)
    assert params["streamed"] == 1 and params["usage_known"] == 1 and len(params["ts_local"]) == 19
