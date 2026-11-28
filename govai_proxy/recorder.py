"""Per-request context and usage recording (Oracle, via usage.UsageStore).

Rows are written on a small thread pool so a slow or unreachable database never
delays a response, and every failure is logged, never raised.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import Settings
from . import usage as usage_mod

log = logging.getLogger("govai_proxy")

_STORE_RETRY_SECONDS = 300.0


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

    def _write(self, row: dict) -> None:
        store = self.store()
        if store is None:
            return
        try:
            store.record(**row)
        except Exception as exc:  # never let bookkeeping break a request
            log.warning("usage recording skipped: %s", exc)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        store = self._store
        if store is not None and hasattr(store, "close"):
            store.close()


def _tokens_text(usage: dict | None) -> str:
    if not usage:
        return "unknown"
    return f"{usage.get('prompt_tokens', '?')}+{usage.get('completion_tokens', '?')}"
