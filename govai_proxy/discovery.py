"""Which models does a GovAI endpoint offer, and which of them cope with large inputs?

GovAI has no model list: it passes the model name on to OpenAI and reports
OpenAI's answer. So discovery tries names:

1. availability (cheap): one tiny request per candidate name. The answer says
   available / retired by OpenAI / not a chat model / not offered.
2. large input (costly): for each available model, a code-review prompt of the
   chosen size, streamed; the time to the first token is what GovAI's gateway
   limits (about 30 s, then HTTP 504). Reading stops at the first token, so the
   output is not paid for - the input is (about 4 characters per token).

Used by /admin and from the command line on the server:
    python -m govai_proxy.discovery [--large 600000] [--endpoint govai] [--models a,b,c]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .tls import ssl_context

# Chat model names to try (OpenAI's current and recent ones). Editable per
# endpoint on /admin ("Model names to try").
DEFAULT_CANDIDATES = (
    "gpt-5.2", "gpt-5.1", "gpt-5", "gpt-5-mini", "gpt-5-nano", "o3", "o4-mini", "o3-mini", "o1",
    "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o", "gpt-4o-mini",
)
TIMEOUT_STATUSES = {504, 524}
FIRST_TOKEN_LIMIT = 30.0  # GovAI's gateway, measured


@dataclass
class ProbeResult:
    model: str
    status: str  # available | retired | not chat | not offered | error | ok | timeout | too large
    detail: str = ""
    seconds: float | None = None  # availability: whole reply; large input: time to first token
    reported: str = ""  # model version GovAI reports, e.g. gpt-4.1-2025-04-14

    @property
    def passed(self) -> bool:
        return self.status in ("available", "ok")


def _classify_error(status: int, text: str) -> tuple[str, str]:
    title = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
    if status in TIMEOUT_STATUSES or (title and "time-out" in title.group(1).lower()):
        return "timeout", f"no first token within about {FIRST_TOKEN_LIMIT:.0f} s (HTTP {status})"
    if title:
        return "too large", f"HTTP {status} '{' '.join(title.group(1).split())}': input over the model's context window"
    try:
        details = json.loads(text).get("details") or json.loads(text).get("message") or text
    except (ValueError, AttributeError):
        details = text
    details = str(details)
    low = details.lower()
    if "deprecated" in low:
        return "retired", "retired by OpenAI"
    if "not a chat model" in low:
        return "not chat", "not a chat model (not usable through chat/completions)"
    if "does not exist" in low or "do not have access" in low:
        return "not offered", "not offered to GovAI"
    return "error", f"HTTP {status}: {details[:200]}"


def _client(base_url: str, ssl_trust: str, ca_bundle: str, read_timeout: float,
            transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=base_url.rstrip("/"), verify=ssl_context(ssl_trust, ca_bundle),
                             timeout=httpx.Timeout(read_timeout, connect=15.0), transport=transport)


async def check_available(base_url: str, api_key: str, models: list[str], *, ssl_trust: str = "system",
                          ca_bundle: str = "", concurrency: int = 4,
                          transport: httpx.AsyncBaseTransport | None = None) -> list[ProbeResult]:
    sem = asyncio.Semaphore(concurrency)
    async with _client(base_url, ssl_trust, ca_bundle, 60.0, transport) as c:
        async def one(model: str) -> ProbeResult:
            async with sem:
                t = time.monotonic()
                try:
                    r = await c.post("/chat/completions", headers={"Authorization": f"Bearer {api_key}"},
                                     json={"model": model, "messages": [{"role": "user", "content": "Reply with exactly: ok"}]})
                except httpx.HTTPError as exc:
                    return ProbeResult(model, "error", f"{type(exc).__name__}: {exc}")
                dt = time.monotonic() - t
                if r.status_code == 200:
                    try:
                        reported = str(r.json().get("model") or "")
                    except ValueError:
                        reported = ""
                    return ProbeResult(model, "available", "", dt, reported)
                status, detail = _classify_error(r.status_code, r.text)
                return ProbeResult(model, status, detail, dt)
        return list(await asyncio.gather(*(one(m) for m in models)))


def review_prompt(size: int) -> str:
    """A code-review request of about `size` characters (this package's own source,
    repeated): realistic for the coding agents that send large inputs."""
    code = "".join(p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("*.py")))
    return ("Review this code and list the 3 most important problems, briefly.\n\n"
            + (code * (size // max(len(code), 1) + 1))[:size])


async def check_large_input(base_url: str, api_key: str, models: list[str], size: int, *, ssl_trust: str = "system",
                            ca_bundle: str = "", concurrency: int = 3,
                            transport: httpx.AsyncBaseTransport | None = None) -> list[ProbeResult]:
    prompt = review_prompt(size)
    sem = asyncio.Semaphore(concurrency)
    async with _client(base_url, ssl_trust, ca_bundle, FIRST_TOKEN_LIMIT + 30, transport) as c:
        async def one(model: str) -> ProbeResult:
            async with sem:
                t = time.monotonic()
                body = {"model": model, "stream": True, "messages": [{"role": "user", "content": prompt}]}
                try:
                    async with c.stream("POST", "/chat/completions", json=body,
                                        headers={"Authorization": f"Bearer {api_key}", "Accept": "text/event-stream"}) as r:
                        if r.status_code != 200:
                            status, detail = _classify_error(r.status_code, (await r.aread()).decode("utf-8", "replace"))
                            return ProbeResult(model, status, detail, time.monotonic() - t)
                        async for line in r.aiter_lines():
                            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                                continue
                            try:
                                choices = json.loads(line[5:]).get("choices") or []
                            except ValueError:
                                continue
                            delta = (choices[0] or {}).get("delta") if choices else None
                            if isinstance(delta, dict) and delta.get("content"):
                                # First token: that is all this check needs. Leaving the
                                # block closes the stream, so the rest is not generated.
                                return ProbeResult(model, "ok", "", time.monotonic() - t)
                        return ProbeResult(model, "error", "the stream ended without any text", time.monotonic() - t)
                except httpx.TimeoutException:
                    return ProbeResult(model, "timeout", "no response from GovAI", time.monotonic() - t)
                except httpx.HTTPError as exc:
                    return ProbeResult(model, "error", f"{type(exc).__name__}: {exc}", time.monotonic() - t)
        return list(await asyncio.gather(*(one(m) for m in models)))


# ------------------------------------------------------------------ command line


def _print(title: str, results: list[ProbeResult]) -> None:
    print(f"\n{title}")
    for r in results:
        secs = f"{r.seconds:6.1f}s" if r.seconds is not None else "       "
        extra = r.reported or r.detail
        print(f"  {r.model:<16} {r.status:<12} {secs}  {extra}")


def main(argv: list[str] | None = None) -> int:
    from .config import load_settings
    from .runtime_config import ConfigFile, from_settings

    ap = argparse.ArgumentParser(description="Find which models a GovAI endpoint offers and which handle large inputs.")
    ap.add_argument("--endpoint", default="", help="GovAI endpoint name from data/settings.json (default: the first)")
    ap.add_argument("--models", default="", help="comma-separated names to try (default: the built-in list)")
    ap.add_argument("--large", type=int, default=0, metavar="CHARS",
                    help="also check each available model with a prompt of this many characters, e.g. 600000 "
                         "(costs about CHARS/4 input tokens per model)")
    args = ap.parse_args(argv)

    base = load_settings()
    path = Path(base.data_dir) / "settings.json"
    cfg = ConfigFile(path).load_or_seed(base) if path.is_file() else from_settings(base)
    eps = [e for e in cfg.endpoints if e.kind == "govai" and (not args.endpoint or e.name == args.endpoint)]
    if not eps:
        print("No GovAI endpoint found.", file=sys.stderr)
        return 1
    ep = eps[0]
    s = cfg.apply(base)
    candidates = [m.strip() for m in args.models.split(",") if m.strip()] or list(
        _split(ep.options.get("discovery_candidates", "")) or DEFAULT_CANDIDATES)
    print(f"Endpoint {ep.name}: {ep.base_url}")
    avail = asyncio.run(check_available(ep.base_url, ep.api_key, candidates, ssl_trust=s.ssl_trust, ca_bundle=s.ssl_ca_bundle))
    _print("Availability (tiny request):", avail)
    ok = [r.model for r in avail if r.passed]
    print(f"\nAvailable: {', '.join(ok) or 'none'}")
    if args.large and ok:
        large = asyncio.run(check_large_input(ep.base_url, ep.api_key, ok, args.large,
                                              ssl_trust=s.ssl_trust, ca_bundle=s.ssl_ca_bundle))
        _print(f"Large input ({args.large:,} characters, time to first token):", large)
        print(f"\nFirst token within the limit at {args.large:,} characters: "
              f"{', '.join(r.model for r in large if r.passed) or 'none'}")
    return 0


def _split(text: str) -> list[str]:
    return [p.strip() for p in str(text or "").replace("\n", ",").split(",") if p.strip()]


if __name__ == "__main__":
    sys.exit(main())
