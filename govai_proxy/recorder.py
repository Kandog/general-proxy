"""Per-request context and usage recording (Oracle, via usage.UsageStore).

Rows are written on a small thread pool so a slow or unreachable database never
delays a response, and every failure is logged, never raised.

When Oracle is configured but a row cannot be written (database down, network,
pool exhausted), the row is appended to a local file instead
(DATA_DIR/usage-pending.jsonl, one JSON row per line, with the request's own
timestamp). After the next row that does reach Oracle, the saved rows are sent
to Oracle in order and removed from the file, so the usage table ends up
complete once the database is back. The file never grows past
USAGE_PENDING_MAX_MB; beyond that new rows are dropped (and logged).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import Settings
from . import usage as usage_mod

log = logging.getLogger("govai_proxy")

_STORE_RETRY_SECONDS = 300.0
REPLAY_BATCH = 500  # rows sent from the file per successful write (bounds one replay)


@dataclass
class RequestInfo:
    """What is known about a /v1 request when it arrives."""

    client_ip: str
    method: str
    endpoint: str  # path after /v1/, e.g. "chat/completions"
    model: str | None = None
    stream: bool = False
    route: str = "local"  # "govai" or "local"
    started: float = field(default_factory=time.monotonic)

    @property
    def latency_ms(self) -> float:
        return (time.monotonic() - self.started) * 1000.0


class Recorder:
    def __init__(self, settings: Settings, store: Any = None, store_factory: Callable[[], Any] | None = None):
        self.settings = settings
        self._store = store
        self._factory = store_factory or (lambda: usage_mod.UsageStore.for_config(settings.oracle_config()))
        self._failed_until = 0.0
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="usage")
        self.synchronous = False  # tests: write rows inline
        self._file_lock = threading.Lock()  # the pending file: appends and replays
        self._replay_lock = threading.Lock()
        self._saving = False  # currently writing to the file (log the switch once)
        self._full_warned = False

    def store(self):
        """The usage store, built on first use; None when Oracle is not configured
        (retried every 5 minutes, so fixing .env needs no restart)."""
        if self._store is None and time.monotonic() >= self._failed_until:
            try:
                self._store = self._factory()
            except Exception as exc:
                self._failed_until = time.monotonic() + _STORE_RETRY_SECONDS
                log.error(
                    "usage store disabled (%s: %s); proxying continues, usage is not recorded. "
                    "Set ORACLE_DSN/ORACLE_USER/ORACLE_PASSWORD in .env and run oracle-schema.sql.",
                    type(exc).__name__, exc,
                )
        return self._store

    def record(self, info: RequestInfo, *, status: int, model: str | None, usage: dict | None,
               finish_reason: str | None, streamed: bool | None) -> None:
        row = dict(
            client_ip=info.client_ip,
            method=info.method,
            endpoint=info.endpoint,
            status=status,
            model=model or info.model,
            usage=usage,
            latency_ms=info.latency_ms,
            finish_reason=finish_reason,
            streamed=info.stream if streamed is None else streamed,
            ts=time.time(),  # when the request finished: kept if the row waits in the file
        )
        log.info(
            "[%s] done route=%s status=%s model=%s tokens=%s latency=%.0fms",
            info.client_ip, info.route, status, row["model"],
            _tokens_text(usage), row["latency_ms"],
        )
        if not (200 <= status < 300) and not self.settings.record_non_2xx:
            return
        if self.synchronous:
            self._write(row)
        else:
            self._pool.submit(self._write, row)

    # ----------------------------------------------------------- writing rows

    @property
    def pending_path(self) -> Path:
        return Path(self.settings.data_dir) / "usage-pending.jsonl"

    def _oracle_configured(self) -> bool:
        return self._store is not None or bool(self.settings.oracle_dsn)

    def _write(self, row: dict) -> None:
        if not self._oracle_configured():
            return  # no usage store at all: nothing to save rows for
        store = self.store()
        ok = False
        if store is not None:
            try:
                ok = bool(store.record(**row))
            except Exception as exc:  # never let bookkeeping break a request
                log.warning("usage row not written to Oracle: %s", exc)
        if not ok:
            self._save_pending(row)
            return
        if self._saving:
            self._saving = False
            log.info("usage store reachable again; sending the rows saved in %s", self.pending_path)
        self.replay_pending(store)

    def _save_pending(self, row: dict) -> None:
        path = self.pending_path
        limit = max(1, int(getattr(self.settings, "usage_pending_max_mb", 100))) * 1024 * 1024
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._file_lock:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                size = path.stat().st_size if path.exists() else 0
                if size + len(line) > limit:
                    if not self._full_warned:
                        self._full_warned = True
                        log.error("usage file %s reached USAGE_PENDING_MAX_MB (%d MB): new usage rows are "
                                  "dropped until Oracle is reachable again", path, limit // (1024 * 1024))
                    return
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line)
            except OSError as exc:
                log.error("usage row lost: Oracle unavailable and %s not writable (%s)", path, exc)
                return
        if not self._saving:
            self._saving = True
            log.warning("usage store unavailable: usage rows are saved to %s and sent to Oracle when it is back",
                        path)

    def replay_pending(self, store=None) -> int:
        """Send saved rows to Oracle, oldest first, up to REPLAY_BATCH; returns how
        many were sent. Stops at the first row Oracle refuses (it stays in the file)."""
        store = store or self.store()
        path = self.pending_path
        if store is None or not path.exists():
            return 0
        if not self._replay_lock.acquire(blocking=False):
            return 0  # another worker is already replaying
        try:
            with self._file_lock:
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    return 0
            sent = 0
            done = 0  # lines handled (sent, or unreadable and dropped)
            for raw in lines[:REPLAY_BATCH]:
                try:
                    row = json.loads(raw)
                except ValueError:
                    log.warning("dropping an unreadable line in %s", path)
                    done += 1
                    continue
                try:
                    ok = bool(store.record(**row))
                except Exception as exc:
                    log.warning("replaying a saved usage row failed: %s", exc)
                    ok = False
                if not ok:
                    break
                sent += 1
                done += 1
            if done:
                with self._file_lock:
                    # Rows appended while replaying are kept: re-read, drop only what was handled.
                    current = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
                    rest = current[done:]
                    if rest:
                        tmp = path.with_name(path.name + ".tmp")
                        tmp.write_text("\n".join(rest) + "\n", encoding="utf-8")
                        os.replace(tmp, path)
                    else:
                        path.unlink(missing_ok=True)
                        self._full_warned = False
                log.info("sent %d saved usage row(s) to Oracle; %d still waiting in %s", sent, len(rest), path)
            return sent
        finally:
            self._replay_lock.release()

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        store = self._store
        if store is not None and hasattr(store, "close"):
            store.close()


def _tokens_text(usage: dict | None) -> str:
    if not usage:
        return "unknown"
    return f"{usage.get('prompt_tokens', '?')}+{usage.get('completion_tokens', '?')}"
