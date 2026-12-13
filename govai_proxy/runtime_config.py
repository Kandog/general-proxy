"""Runtime settings kept in data/settings.json and edited on /admin.

Two layers:
- .env holds what the process needs before it can serve anything (admin
  password and IP allowlist, Oracle login, port, logging, data folder). It is
  read once at start-up.
- data/settings.json holds everything an admin may change while the proxy runs:
  client API keys, CORS, trusted proxies, limits, HTTPS trust, and the list of
  AI endpoints. On first start it is created from .env, so an existing
  deployment keeps behaving the same.

An endpoint is one upstream:
- kind "govai":  GovAI-style chat API; requests are translated (text only,
  emulated tools, Anthropic /v1/messages), see openai_api / anthropic_api.
- kind "openai": an OpenAI-compatible server (LM Studio, llama.cpp, another
  proxy); requests are passed through unchanged.
A request goes to the first enabled endpoint that lists its model; a model no
endpoint lists goes to the default endpoint (kind "openai"), which also takes
every other /v1 path.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .discovery import DEFAULT_CANDIDATES

log = logging.getLogger("govai_proxy")

KINDS = ("govai", "openai")
NAME_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,39}\Z")

# General settings the admin page may change: field name -> type.
GENERAL_FIELDS: dict[str, type] = {
    "api_keys": list,
    "cors_origins": str,
    "trusted_proxies": str,
    "max_content_length": int,
    "record_non_2xx": bool,
    "log_prompt_preview": int,
    "log_bodies": bool,
    "ssl_trust": str,
    "ssl_ca_bundle": str,
}

# Options per endpoint kind: option name -> (type, default).
GOVAI_OPTIONS: dict[str, tuple[type, Any]] = {
    "max_tokens_cap": (int, 16384),
    "upstream_stream": (bool, True),
    "system_prefix": (str, ""),
    "request_timeout": (int, 600),
    "timeout_fallback_model": (str, ""),
    "discovery_candidates": (str, ", ".join(DEFAULT_CANDIDATES)),
}
OPENAI_OPTIONS: dict[str, tuple[type, Any]] = {
    "key_header": (str, "Authorization"),
    "key_prefix": (str, "Bearer "),
    "connect_timeout": (int, 5),
    "read_timeout": (int, 300),
}

# .env names that settings.json takes over once it exists (warned about at start-up).
MANAGED_ENV = (
    "GOVAI_BASE_URL", "GOVAI_API_KEY", "GOVAI_MODELS", "GOVAI_DEFAULT_MODEL", "MAX_TOKENS_CAP", "UPSTREAM_STREAM",
    "SYSTEM_PREFIX", "REQUEST_TIMEOUT", "GOVAI_TIMEOUT_FALLBACK_MODEL", "AI_ENDPOINT", "AI_API_KEY",
    "TARGET_API_KEY_HEADER", "TARGET_API_KEY_PREFIX", "UPSTREAM_CONNECT_TIMEOUT", "UPSTREAM_READ_TIMEOUT",
    "API_KEY", "PROXY_API_KEY", "CORS_ORIGINS", "TRUSTED_PROXIES", "MAX_CONTENT_LENGTH", "RECORD_NON_2XX",
    "LOG_PROMPT_PREVIEW", "LOG_BODIES", "SSL_TRUST", "SSL_CA_BUNDLE",
)


def options_for(kind: str) -> dict[str, tuple[type, Any]]:
    return GOVAI_OPTIONS if kind == "govai" else OPENAI_OPTIONS


@dataclass
class Endpoint:
    name: str
    kind: str
    base_url: str
    api_key: str = ""
    models: list[str] = field(default_factory=list)
    enabled: bool = True
    default: bool = False  # takes unknown models and other /v1 paths (kind "openai" only)
    options: dict[str, Any] = field(default_factory=dict)

    def option(self, name: str) -> Any:
        typ, default = options_for(self.kind)[name]
        return self.options.get(name, default)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Endpoint":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class RuntimeConfig:
    general: dict[str, Any]
    endpoints: list[Endpoint]

    def to_json(self) -> dict[str, Any]:
        return {"version": 1, "general": self.general, "endpoints": [e.to_json() for e in self.endpoints]}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RuntimeConfig":
        return cls(general=dict(data.get("general") or {}),
                   endpoints=[Endpoint.from_json(e) for e in data.get("endpoints") or []])

    def apply(self, base: Settings) -> Settings:
        """The process Settings with the general values from this file applied."""
        values = {k: v for k, v in self.general.items() if k in GENERAL_FIELDS}
        return dataclasses.replace(base, **values)


# ------------------------------------------------------------------ seeding


def from_settings(s: Settings) -> RuntimeConfig:
    """The config an existing .env describes: a GovAI endpoint and a local one."""
    general = {name: getattr(s, name) for name in GENERAL_FIELDS}
    govai = Endpoint(
        name="govai", kind="govai", base_url=s.govai_base_url, api_key=s.govai_api_key, models=list(s.models),
        options={"max_tokens_cap": s.max_tokens_cap, "upstream_stream": s.upstream_stream,
                 "system_prefix": s.system_prefix, "request_timeout": int(s.request_timeout),
                 "timeout_fallback_model": s.timeout_fallback_model},
    )
    local = Endpoint(
        name="local", kind="openai", base_url=s.local_base_url, api_key=s.local_api_key, default=True,
        options={"key_header": s.local_key_header, "key_prefix": s.local_key_prefix,
                 "connect_timeout": s.upstream_connect_timeout, "read_timeout": s.upstream_read_timeout},
    )
    return RuntimeConfig(general=general, endpoints=[govai, local])


def endpoint_settings(general: Settings, ep: Endpoint) -> Settings:
    """Settings for one endpoint's client (GovAIClient / LocalClient read these fields)."""
    if ep.kind == "govai":
        return dataclasses.replace(
            general, govai_base_url=ep.base_url.rstrip("/"), govai_api_key=ep.api_key, models=list(ep.models),
            default_model=ep.models[0] if ep.models else general.default_model,
            max_tokens_cap=int(ep.option("max_tokens_cap")), upstream_stream=bool(ep.option("upstream_stream")),
            system_prefix=str(ep.option("system_prefix")), request_timeout=float(ep.option("request_timeout")),
            timeout_fallback_model=str(ep.option("timeout_fallback_model")),
        )
    return dataclasses.replace(
        general, local_base_url=ep.base_url.rstrip("/"), local_api_key=ep.api_key,
        local_key_header=str(ep.option("key_header")), local_key_prefix=str(ep.option("key_prefix")),
        upstream_connect_timeout=int(ep.option("connect_timeout")), upstream_read_timeout=int(ep.option("read_timeout")),
    )


# --------------------------------------------------------------- validation


def validate(cfg: RuntimeConfig) -> list[str]:
    """Problems that would stop the proxy from routing correctly; [] when fine."""
    errors: list[str] = []
    g = cfg.general
    if not g.get("api_keys"):
        errors.append("At least one client API key is required: without one every /v1 request is refused.")
    if g.get("ssl_trust") not in ("system", "certifi"):
        errors.append("HTTPS trust must be 'system' or 'certifi'.")
    ca = g.get("ssl_ca_bundle") or ""
    if ca and not Path(ca).is_file():
        errors.append(f"CA bundle file not found: {ca}")
    for name in ("max_content_length", "log_prompt_preview"):
        if not isinstance(g.get(name), int) or g[name] < 0:
            errors.append(f"{name} must be a whole number of 0 or more.")

    names, model_owner = set(), {}
    defaults = [e for e in cfg.endpoints if e.default]
    if not cfg.endpoints:
        errors.append("Add at least one endpoint.")
    for ep in cfg.endpoints:
        label = f"Endpoint '{ep.name or '?'}'"
        if not NAME_RE.match(ep.name or ""):
            errors.append(f"{label}: the name must be 1-40 lowercase letters, digits, '-' or '_'.")
        if ep.name in names:
            errors.append(f"{label}: the name is used twice.")
        names.add(ep.name)
        if ep.kind not in KINDS:
            errors.append(f"{label}: kind must be govai or openai.")
            continue
        if not re.match(r"\Ahttps?://[^\s/]+", ep.base_url or ""):
            errors.append(f"{label}: the URL must start with http:// or https://.")
        if ep.kind == "openai" and ep.base_url and not ep.base_url.rstrip("/").endswith("/v1"):
            errors.append(f"{label}: an OpenAI-compatible URL normally ends with /v1 (e.g. http://127.0.0.1:8080/v1).")
        if ep.kind == "govai" and not ep.models:
            errors.append(f"{label}: list at least one model (requests are routed to it by model name).")
        if ep.default and ep.kind != "openai":
            errors.append(f"{label}: only an OpenAI-compatible endpoint can be the default.")
        for opt, (typ, _) in options_for(ep.kind).items():
            value = ep.options.get(opt)
            if typ is int and value is not None and (not isinstance(value, int) or value < 0):
                errors.append(f"{label}: {opt} must be a whole number of 0 or more.")
        if ep.enabled:
            for m in ep.models:
                if m in model_owner:
                    errors.append(f"Model '{m}' is listed by both '{model_owner[m]}' and '{ep.name}'.")
                model_owner[m] = ep.name
    if len(defaults) > 1:
        errors.append("Only one endpoint can be the default.")
    if defaults and not defaults[0].enabled:
        errors.append("The default endpoint must be enabled.")
    return errors


# ------------------------------------------------------------- file storage


class ConfigFile:
    """data/settings.json: read at start-up, written atomically by /admin.

    The previous version is kept as settings.json.bak. The file holds secrets
    (endpoint and client keys): keep the data folder out of web serving and
    readable only by the app pool and administrators."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)

    def load_or_seed(self, base: Settings) -> RuntimeConfig:
        if self.path.is_file():
            cfg = RuntimeConfig.from_json(json.loads(self.path.read_text(encoding="utf-8")))
            present = [k for k in MANAGED_ENV if os.environ.get(k)]
            if present:
                log.info("runtime settings come from %s (edit them on /admin); these .env values are only used "
                         "to create that file and are now ignored: %s", self.path, ", ".join(present))
            return cfg
        cfg = from_settings(base)
        self.save(cfg)
        log.info("created %s from .env; from now on edit these settings on /admin", self.path)
        return cfg

    def save(self, cfg: RuntimeConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(cfg.to_json(), indent=2, ensure_ascii=False)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".settings-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            if self.path.exists():
                os.replace(self.path, self.path.with_name(self.path.name + ".bak"))
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
