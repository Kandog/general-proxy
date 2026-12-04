import asyncio
import logging

from govai_proxy.upstream import ChatRequest, GovAIClient

AUTH = {"Authorization": "Bearer x"}
BODY = {"model": "gpt-4o", "messages": [{"role": "system", "content": "S" * 50000}, {"role": "user", "content": "the question"}]}


def reply_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("<- GovAI")]


def test_stream_logs_summary_when_done(client, govai, caplog):
    caplog.set_level(logging.INFO, logger="govai_proxy")
    govai.reply("Streamed reply text.")
    client.post("/v1/chat/completions", headers=AUTH, json={**BODY, "stream": True})
    lines = reply_lines(caplog)
    assert len(lines) == 1
    assert lines[0].startswith("<- GovAI ok in ") and "chars=20 finish=stop" in lines[0]


def test_non_stream_logs_tokens(make_client, settings, govai, caplog):
    # GovAI reports token counts only on non-streamed replies (UPSTREAM_STREAM=false).
    settings.upstream_stream = False
    caplog.set_level(logging.INFO, logger="govai_proxy")
    make_client().post("/v1/chat/completions", headers=AUTH, json=BODY)
    assert "tokens=11+5" in reply_lines(caplog)[0]


def test_log_bodies_shows_last_message_and_reply(settings, govai, caplog):
    from fastapi.testclient import TestClient

    from govai_proxy.app import create_app

    caplog.set_level(logging.INFO, logger="govai_proxy")
    settings.log_bodies = True
    govai.reply("Here is the answer.")
    with TestClient(create_app(settings, transport=govai.transport())) as c:
        c.post("/v1/chat/completions", headers=AUTH, json={**BODY, "stream": True})
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "last message (user):\nthe question" in text
    assert "reply:\nHere is the answer." in text
    assert "S" * 1000 not in text  # system prompt not dumped


def test_upstream_error_logged(settings, govai, caplog):
    from fastapi.testclient import TestClient

    from govai_proxy.app import create_app

    caplog.set_level(logging.INFO, logger="govai_proxy")
    settings.govai_api_key = "wrong"
    with TestClient(create_app(settings, transport=govai.transport())) as c:
        c.post("/v1/chat/completions", headers=AUTH, json={**BODY, "stream": True})
    assert "HTTP 401: Unauthenticated." in reply_lines(caplog)[0]


def test_closing_stream_early_closes_upstream(settings, govai, caplog):
    caplog.set_level(logging.INFO, logger="govai_proxy")
    govai.reply("x" * 200)

    async def run():
        client = GovAIClient(settings, transport=govai.transport())
        gen = client.stream(ChatRequest("gpt-4o", [{"role": "user", "content": "hi"}]), "govai-secret")
        await gen.__anext__()
        await gen.aclose()  # what happens when the client disconnects
        await client.aclose()

    asyncio.run(run())
    line = reply_lines(caplog)[0]
    assert "cancelled (client disconnected)" in line
