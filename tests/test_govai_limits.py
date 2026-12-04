"""GovAI's limits seen in production: its gateway drops a request that sends
nothing for ~30 s (504), and a prompt beyond the model's context window comes
back as GovAI's HTML "Server Error" page (500)."""

AUTH = {"Authorization": "Bearer anything"}
BIG = {"messages": [{"role": "user", "content": "review this code " * 500}]}


def test_timeout_gives_an_actionable_message(client, govai, store):
    govai.timeout_models = {"gpt-4o"}
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **BIG})
    assert r.status_code == 504
    msg = r.json()["error"]["message"]
    assert "about 30 seconds" in msg and "gpt-4.1" in msg and "<html" not in msg.lower()


def test_streamed_timeout_message(client, govai):
    govai.timeout_models = {"gpt-4o"}
    r = client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, **BIG})
    assert r.status_code == 504 and "about 30 seconds" in r.json()["error"]["message"]


def test_html_server_error_is_explained(client, govai):
    govai.context_error = True
    r = client.post("/v1/messages", headers={"x-api-key": "anything"}, json={"model": "gpt-4o", "max_tokens": 10, **BIG})
    assert r.status_code == 500
    msg = r.json()["error"]["message"]
    assert "Server Error | GovAI" in msg and "context window" in msg and "<!DOCTYPE" not in msg


def test_timeout_falls_back_to_configured_model(make_client, settings, govai, store):
    settings.timeout_fallback_model = "gpt-4o-mini"
    govai.timeout_models = {"gpt-4o"}
    r = make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **BIG})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "Hello from GovAI."
    assert [q["model"] for q in govai.requests] == ["gpt-4o", "gpt-4o-mini"]
    assert store.rows[-1]["model"] == "gpt-4o-mini"  # the row says which model answered


def test_fallback_for_streamed_requests(make_client, settings, govai):
    settings.timeout_fallback_model = "gpt-4o-mini"
    govai.timeout_models = {"gpt-4o"}
    r = make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", "stream": True, **BIG})
    assert r.status_code == 200 and "Hello" in r.text


def test_no_fallback_by_default(client, govai):
    govai.timeout_models = {"gpt-4o"}
    client.post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **BIG})
    assert [q["model"] for q in govai.requests] == ["gpt-4o"]


def test_no_fallback_for_other_errors(make_client, settings, govai):
    settings.timeout_fallback_model = "gpt-4o-mini"
    govai.context_error = True
    make_client().post("/v1/chat/completions", headers=AUTH, json={"model": "gpt-4o", **BIG})
    assert len(govai.requests) == 1
