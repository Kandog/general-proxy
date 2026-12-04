"""The live routing table: one client per enabled endpoint, swapped as a whole
when /admin saves new settings (requests already running keep the clients they
started with; the old clients are closed once those have had time to finish)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings
from .local_api import LocalClient
from .runtime_config import Endpoint, RuntimeConfig, endpoint_settings
from .upstream import GovAIClient

log = logging.getLogger("govai_proxy")

# Old clients are closed this long after a reload: longer than any request
# (IIS's requestTimeout is 15 minutes).
CLOSE_OLD_CLIENTS_AFTER = 16 * 60


@dataclass
class Backend:
    endpoint: Endpoint
    settings: Settings  # general settings + this endpoint's URL, key, models and options
    client: Any  # GovAIClient for kind "govai", LocalClient for kind "openai"

    @property
    def name(self) -> str:
        return self.endpoint.name

    @property
    def kind(self) -> str:
        return self.endpoint.kind


class Runtime:
    def __init__(self, settings: Settings, cfg: RuntimeConfig,
                 transports: dict[str, httpx.AsyncBaseTransport | None] | None = None):
        transports = transports or {}
        self.config = cfg
        self.settings = settings  # general settings for the gatekeeper, recorder and logging
        self.backends: list[Backend] = []
        for ep in cfg.endpoints:
            if not ep.enabled:
                continue
            s = endpoint_settings(settings, ep)
            transport = transports.get(ep.name) or transports.get(ep.kind)
            client = GovAIClient(s, transport=transport) if ep.kind == "govai" else LocalClient(s, transport=transport)
            self.backends.append(Backend(ep, s, client))
        self._by_model = {m: b for b in self.backends for m in b.endpoint.models}
        self.default = next((b for b in self.backends if b.endpoint.default), None)

    def route(self, model: str | None) -> Backend | None:
        """The backend for a model: the endpoint that lists it, else the default."""
        if model and model in self._by_model:
            return self._by_model[model]
        return self.default

    def describe(self) -> str:
        parts = []
        for b in self.backends:
            models = ",".join(b.endpoint.models) or ("(all others)" if b.endpoint.default else "-")
            parts.append(f"{b.name}[{b.kind}] {b.endpoint.base_url} models={models}")
        return " | ".join(parts) or "no endpoints enabled"

    async def aclose(self) -> None:
        for b in self.backends:
            try:
                await b.client.aclose()
            except Exception as exc:  # closing must not fail a reload or shutdown
                log.warning("closing client for %s failed: %s", b.name, exc)

    def close_later(self, delay: float = CLOSE_OLD_CLIENTS_AFTER) -> None:
        async def later():
            await asyncio.sleep(delay)
            await self.aclose()

        try:
            asyncio.get_running_loop().create_task(later())
        except RuntimeError:  # no loop (tests): nothing is listening any more
            pass
