"""Client identity: the real client IP behind IIS and the API key check.
Ported from the Router proxy's app.py.

Client IP: under IIS (httpPlatformHandler, see web.config) the only TCP peer
the app sees is IIS on 127.0.0.1. The URL Rewrite rule in web.config copies
IIS's {REMOTE_ADDR} into X-Real-IP, overwriting anything the client sent. That
header is trusted ONLY when the TCP peer is a trusted proxy (TRUSTED_PROXIES,
loopback by default); every other client-supplied header (X-Forwarded-For,
Forwarded, ...) is ignored so callers cannot choose their own "client IP".
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
from functools import lru_cache

from fastapi import Request

from .usage import IP_UNAVAILABLE

log = logging.getLogger("govai_proxy")

SENSITIVE_HEADERS = frozenset({"authorization", "proxy-authorization", "x-api-key", "cookie", "set-cookie"})
SENSITIVE_ARGS = frozenset({"api_key"})


class AuthError(Exception):
    def __init__(self, status: int, message: str, retry_after: int = 0):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


# ----------------------------------------------------------------- client IP


@lru_cache(maxsize=16)
def _networks(spec: str) -> tuple:
    nets = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            log.warning("ignoring invalid TRUSTED_PROXIES entry %r", item)
    return tuple(nets)


def _is_valid_ip(ip: str) -> bool:
    try:
        ipaddress.ip_address((ip or "").strip())
        return True
    except ValueError:
        return False


def _is_port(value: str) -> bool:
    return value.isdigit() and 0 < int(value) <= 65535


def _candidates(entry: str) -> list[str]:
    """Possible readings of one header entry: as written, inside brackets,
    without a :port suffix, inside quotes (forms IIS/ARR actually send)."""
    text = (entry or "").strip()
    out: list[str] = []

    def add(value: str) -> None:
        value = (value or "").strip()
        if value[:1] in ('"', "'"):
            end = value.find(value[0], 1)
            value = value[1:end] if end != -1 else value[1:]
        value = value.strip().strip('"').strip("'").strip()
        if "%25" in value:
            value = value.split("%25")[0]
        elif "%" in value and ":" in value:
            value = value.split("%")[0]
        if value and value not in out:
            out.append(value)

    add(text)
    lo, hi = text.find("["), text.find("]")
    if lo != -1 and hi > lo:
        add(text[lo + 1 : hi])
    head, sep, tail = text.rpartition(":")
    if sep and _is_port(tail):
        add(head)
    return out


def first_ip(header_value: str) -> str | None:
    for entry in (header_value or "").split(","):
        for candidate in _candidates(entry):
            if _is_valid_ip(candidate):
                return candidate
    return None


def client_ip(request: Request, trusted_proxies: str) -> str:
    peer = request.client.host if request.client else ""
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        return IP_UNAVAILABLE
    if any(addr in net for net in _networks(trusted_proxies)):
        # The peer is IIS (or a local client when run without IIS). Only the
        # X-Real-IP that IIS's rewrite rule sets can name the real client;
        # without it the address is unknown, not 127.0.0.1.
        return first_ip(request.headers.get("x-real-ip", "")) or IP_UNAVAILABLE
    return peer


# ------------------------------------------------------------------ API keys


def _same(a: str, b: str) -> bool:
    try:
        return hmac.compare_digest(a, b)
    except TypeError:  # non-ASCII
        return False


def presented_key(request: Request) -> str:
    key = request.headers.get("x-api-key") or request.query_params.get("api_key") or ""
    if not key:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer":
            key = token.strip()
    return key.strip()


def check_api_key(request: Request, api_keys: list[str]) -> None:
    """Raises AuthError(401) unless the request carries one of api_keys.
    No configured key means every request is refused (fail closed)."""
    key = presented_key(request)
    if not key:
        raise AuthError(401, "Invalid or missing API key")
    if not api_keys:
        log.warning("API_KEY is not configured; refusing /v1 requests. Set API_KEY in .env.")
        raise AuthError(401, "Invalid or missing API key")
    if not any(_same(key, expected) for expected in api_keys):
        raise AuthError(401, "Invalid or missing API key")
