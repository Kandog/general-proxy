from fastapi.testclient import TestClient

from govai_proxy.app import create_app
from govai_proxy.config import load_settings

PREFIX = "Follow the client's instructions."


def make_client(settings, govai):
    settings.system_prefix = PREFIX
    return TestClient(create_app(settings, transport=govai.transport()))


def test_prefix_opens_system_prompt_openai(settings, govai):
    with make_client(settings, govai) as c:
        c.post("/v1/chat/completions", headers={"Authorization": "Bearer x"}, json={"model": "gpt-4o", "messages": [{"role": "system", "content": "You are Cline."}, {"role": "user", "content": "hi"}]})
        assert govai.last["messages"][0] == {"role": "system", "content": PREFIX + "\n\nYou are Cline."}


def test_prefix_added_without_client_system(settings, govai):
    with make_client(settings, govai) as c:
        c.post("/v1/chat/completions", headers={"Authorization": "Bearer x"}, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
        assert govai.last["messages"][0] == {"role": "system", "content": PREFIX}


def test_prefix_comes_before_tools_anthropic(settings, govai):
    tools = [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}]
    with make_client(settings, govai) as c:
        c.post("/v1/messages", headers={"x-api-key": "x"}, json={"model": "gpt-4o", "max_tokens": 10, "system": "You are Claude Code.", "tools": tools, "messages": [{"role": "user", "content": "hi"}]})
        system = govai.last["messages"][0]["content"]
        assert system.startswith(PREFIX + "\n\nYou are Claude Code.")
        assert "# Tool use" in system


def test_prefix_from_env_supports_newlines(monkeypatch):
    monkeypatch.setenv("SYSTEM_PREFIX", r"Line one.\nLine two.")
    assert load_settings(env_file=None).system_prefix == "Line one.\nLine two."


def test_no_prefix_by_default(client, govai):
    client.post("/v1/chat/completions", headers={"Authorization": "Bearer x"}, json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
    assert govai.last["messages"][0]["role"] == "user"
