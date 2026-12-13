"""When Oracle cannot be reached, usage rows go to a local file and are sent to
Oracle, in order and with their original time, once it is back."""

import json
import time

import pytest

from govai_proxy.recorder import Recorder, RequestInfo

AUTH = {"Authorization": "Bearer anything"}
CHAT = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def rec(settings, store, tmp_path):
    settings.data_dir = str(tmp_path)
    settings.oracle_dsn = "dbhost:1521/ORCL"
    r = Recorder(settings, store=store)
    r.synchronous = True
    return r


def row(rec, model="m1", status=200):
    rec.record(RequestInfo(client_ip="10.0.0.1", method="POST", endpoint="chat/completions", model=model),
               status=status, model=model, usage={"prompt_tokens": 3, "completion_tokens": 1},
               finish_reason="stop", streamed=False)


def pending(rec):
    p = rec.pending_path
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def test_rows_saved_while_down_then_replayed_in_order(rec, store):
    store.down = True
    row(rec, "a")
    time.sleep(0.01)
    row(rec, "b")
    saved = pending(rec)
    assert [r["model"] for r in saved] == ["a", "b"] and store.rows == []
    assert saved[0]["client_ip"] == "10.0.0.1" and saved[0]["usage"]["prompt_tokens"] == 3
    original_ts = [r["ts"] for r in saved]

    store.down = False
    row(rec, "c")  # first row that reaches Oracle triggers the replay
    assert [r["model"] for r in store.rows] == ["c", "a", "b"]
    assert [r["ts"] for r in store.rows[1:]] == original_ts  # the request's own time, not the replay's
    assert not rec.pending_path.exists()


def test_replay_stops_when_oracle_fails_again(rec, store):
    store.down = True
    for m in ("a", "b", "c"):
        row(rec, m)
    store.down = False
    store.fail_after = 2  # the new row and one saved row get through, then down again
    row(rec, "d")
    assert [r["model"] for r in store.rows] == ["d", "a"]
    assert [r["model"] for r in pending(rec)] == ["b", "c"]  # nothing lost, nothing duplicated


def test_store_that_cannot_be_built_also_saves(settings, tmp_path):
    settings.data_dir = str(tmp_path)
    settings.oracle_dsn = "dbhost:1521/ORCL"

    def broken():
        raise ValueError("bad settings")

    rec = Recorder(settings, store_factory=broken)
    rec.synchronous = True
    row(rec)
    assert len(pending(rec)) == 1


def test_no_oracle_configured_writes_no_file(settings, tmp_path):
    settings.data_dir = str(tmp_path)
    settings.oracle_dsn = ""
    rec = Recorder(settings, store_factory=lambda: (_ for _ in ()).throw(ValueError("no dsn")))
    rec.synchronous = True
    row(rec)
    assert not rec.pending_path.exists()


def test_file_size_cap(rec, store, settings, caplog):
    settings.usage_pending_max_mb = 1
    store.down = True
    rec.pending_path.write_text("x" * (1024 * 1024 - 10) + "\n", encoding="utf-8")
    row(rec)
    assert rec.pending_path.stat().st_size < 1024 * 1024  # the new row was dropped, not appended
    assert "USAGE_PENDING_MAX_MB" in caplog.text


def test_unreadable_line_is_dropped(rec, store):
    rec.pending_path.write_text('not json\n{"client_ip": "1.2.3.4", "method": "POST", "endpoint": "x", '
                                '"status": 200, "model": "z", "usage": null, "latency_ms": 1, '
                                '"finish_reason": null, "streamed": false, "ts": 1}\n', encoding="utf-8")
    row(rec, "now")
    assert [r["model"] for r in store.rows] == ["now", "z"] and not rec.pending_path.exists()


def test_through_the_app(make_client, settings, store, tmp_path):
    settings.data_dir = str(tmp_path)
    settings.oracle_dsn = "dbhost:1521/ORCL"
    store.down = True
    c = make_client()
    assert c.post("/v1/chat/completions", headers=AUTH, json=CHAT).status_code == 200  # the client never notices
    rec = c.app.state.recorder
    assert len(pending(rec)) == 1 and store.rows == []
    store.down = False
    c.post("/v1/chat/completions", headers=AUTH, json=CHAT)
    assert len(store.rows) == 2 and not rec.pending_path.exists()


def test_real_store_signals_failure(settings, tmp_path):
    """usage.UsageStore.record() returns False when Oracle cannot be reached - the signal the fallback uses."""
    from govai_proxy.usage import UsageStore

    s = UsageStore(dsn="dbhost:1521/ORCL", user="u", password="p")
    s._run = lambda *a, **k: None  # what _run returns when the database is unreachable
    assert s.record(client_ip="1.2.3.4", method="POST", endpoint="x", status=200, model="m", usage=None,
                    latency_ms=1.0, finish_reason=None, streamed=False) is False
