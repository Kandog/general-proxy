"""Settings, read from environment variables and the project's .env file.

The names are the ones the old Router proxy used (AI_ENDPOINT, API_KEY,
ORACLE_*, ...) plus the GovAI ones (GOVAI_*), so a Router
.env keeps working after the merge. A real environment variable wins over .env,
and an EMPTY value counts as absent (IIS sometimes passes empty variables).
A number or boolean that cannot be parsed raises at startup, naming the
variable (see coerce.py), so a typo cannot silently change behaviour.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from .coerce import bool_env, int_env

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_DIR / ".env"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines; existing env vars win; quotes are
    stripped, and '#' only starts a comment at the beginning of a line."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not os.environ.get(key):
            os.environ[key] = value


def _str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _list(name: str, default: list[str]) -> list[str]:
    value = os.environ.get(name)
    if not value or not value.strip():
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class Settings:
    # ------------------------------------------------------------- GovAI
    # Where GovAI lives. The proxy calls f"{base_url}/chat/completions".
    govai_base_url: str = "https://ca.govai.com/api"
    govai_api_key: str = ""
    # Requests for these models go to GovAI; every other model goes to the
    # local AI server (local_base_url). Also listed on /v1/models.
    models: list[str] = field(default_factory=lambda: ["gpt-5.2"])
    default_model: str = "gpt-5.2"
    # Cap on max_completion_tokens sent to GovAI (0 = no cap).
    max_tokens_cap: int = 16384
    # Stream from GovAI for every request, also when the client wants one JSON
    # reply (assembled here). GovAI's gateway drops requests that send nothing
    # for ~30 s; streamed, only the first token must arrive in that time.
    upstream_stream: bool = True
    # Model to retry with when a GovAI model times out before sending anything
    # (e.g. gpt-5 on a large prompt). Empty: no retry.
    timeout_fallback_model: str = ""
    # Text put at the start of the system prompt of every GovAI request.
    system_prefix: str = ""
    request_timeout: float = 600.0
    # Certificates trusted for HTTPS (see tls.py): "system" = the Windows store,
    # which includes a corporate root CA used for HTTPS inspection.
    ssl_trust: str = "system"
    ssl_ca_bundle: str = ""

    # ------------------------------------------------- local AI (Router)
    # OpenAI-compatible server (LM Studio, llama.cpp, ...). Must include /v1:
    # the client's path after /v1 is appended to it as-is.
    local_base_url: str = "http://127.0.0.1:8080/v1"
    # Key to send TO the local server, if it needs one.
    local_api_key: str = ""
    local_key_header: str = "Authorization"
    local_key_prefix: str = "Bearer "
    upstream_connect_timeout: int = 5
    upstream_read_timeout: int = 300

    # ------------------------------------------------------------ clients
    # Keys clients may use (X-API-KEY, x-api-key, Authorization: Bearer, or
    # ?api_key=). API_KEY is the Router's name, PROXY_API_KEY the old GovAI
    # proxy's; both are accepted. With neither set every /v1 request is refused.
    api_keys: list[str] = field(default_factory=list)
    cors_origins: str = "*"
    # Peers allowed to say who the client is (X-Real-IP, set by IIS URL Rewrite).
    trusted_proxies: str = "127.0.0.1/32,::1/128"
    max_content_length: int = 50 * 1024 * 1024

    # ------------------------------------------------------- usage store
    oracle_user: str = ""
    oracle_password: str = ""
    oracle_dsn: str = ""
    oracle_port: int = 1521
    oracle_schema: str = ""
    oracle_table: str = "AI_REQUEST_USAGE"
    oracle_pool_min: int = 1
    oracle_pool_max: int = 4
    usage_retention_days: int = 90
    # Also record upstream error responses (4xx/5xx) as usage rows.
    record_non_2xx: bool = False
    # While Oracle is unreachable, rows wait in DATA_DIR/usage-pending.jsonl
    # (sent to Oracle when it is back); the file stops growing at this size.
    usage_pending_max_mb: int = 100

    # -------------------------------------------------------------- admin
    # /admin password (any user name). Empty: the admin page is switched off.
    admin_password: str = ""
    # Client IPs (or networks) allowed to open /admin; everyone else gets 404.
    admin_allowed_ips: str = "127.0.0.1/32,::1/128"
    # Folder for settings.json (written by /admin; holds secrets).
    data_dir: str = str(PROJECT_DIR / "data")

    # ------------------------------------------------------------ logging
    host: str = "127.0.0.1"
    port: int = 8787
    log_level: str = "info"
    log_dir: str = str(PROJECT_DIR / "logs")
    log_retention_days: int = 30
    # Characters of the last user message written to the request log line (0 = none).
    log_prompt_preview: int = 512
    # Log the latest message sent to GovAI and its full reply.
    log_bodies: bool = False
    # Log one request's forwarding headers once per process (to debug client IPs).
    log_forwarding_diagnostics: bool = False

    @property
    def proxy_api_key(self) -> str:
        """The key local tools (Claude Code, Cline) should use."""
        return self.api_keys[0] if self.api_keys else ""

    def oracle_config(self) -> SimpleNamespace:
        """The attribute names usage.UsageStore.for_config() reads."""
        return SimpleNamespace(
            ORACLE_DSN=self.oracle_dsn, ORACLE_PORT=self.oracle_port,
            ORACLE_USER=self.oracle_user, ORACLE_PASSWORD=self.oracle_password,
            ORACLE_SCHEMA=self.oracle_schema, ORACLE_TABLE=self.oracle_table,
            ORACLE_POOL_MIN=self.oracle_pool_min, ORACLE_POOL_MAX=self.oracle_pool_max,
            USAGE_RETENTION_DAYS=self.usage_retention_days,
        )


def load_settings(env_file: str | os.PathLike[str] | None = DEFAULT_ENV_FILE) -> Settings:
    if env_file:
        _load_dotenv(Path(env_file))
    models = _list("GOVAI_MODELS", ["gpt-5.2"])
    # PROXY_API_KEY first: it is the key the local launchers (claude-govai.ps1,
    # vscode-govai.ps1) hand to Claude Code; API_KEY is what Router clients use.
    keys = [k for k in (_str("PROXY_API_KEY"), _str("API_KEY")) if k]
    return Settings(
        govai_base_url=_str("GOVAI_BASE_URL", "https://ca.govai.com/api").rstrip("/"),
        govai_api_key=_str("GOVAI_API_KEY"),
        models=models,
        default_model=_str("GOVAI_DEFAULT_MODEL", models[0]),
        max_tokens_cap=int_env("MAX_TOKENS_CAP", 16384),
        upstream_stream=bool_env("UPSTREAM_STREAM", True),
        timeout_fallback_model=_str("GOVAI_TIMEOUT_FALLBACK_MODEL"),
        # A literal "\n" in the .env value becomes a line break.
        system_prefix=_str("SYSTEM_PREFIX").replace("\\n", "\n"),
        request_timeout=float(_str("REQUEST_TIMEOUT", "600")),
        ssl_trust=_str("SSL_TRUST", "system").lower(),
        ssl_ca_bundle=_str("SSL_CA_BUNDLE"),
        local_base_url=_str("AI_ENDPOINT", "http://127.0.0.1:8080/v1").rstrip("/"),
        local_api_key=_str("AI_API_KEY"),
        local_key_header=_str("TARGET_API_KEY_HEADER", "Authorization"),
        # Not stripped: the prefix normally ends in a space ("Bearer ").
        local_key_prefix=os.environ.get("TARGET_API_KEY_PREFIX", "Bearer ") or "Bearer ",
        upstream_connect_timeout=int_env("UPSTREAM_CONNECT_TIMEOUT", 5),
        upstream_read_timeout=int_env("UPSTREAM_READ_TIMEOUT", 300),
        api_keys=list(dict.fromkeys(keys)),
        cors_origins=_str("CORS_ORIGINS", "*"),
        trusted_proxies=_str("TRUSTED_PROXIES", "127.0.0.1/32,::1/128"),
        max_content_length=int_env("MAX_CONTENT_LENGTH", 50 * 1024 * 1024),
        oracle_user=_str("ORACLE_USER"),
        oracle_password=os.environ.get("ORACLE_PASSWORD") or os.environ.get("ORACLE_PASS") or "",
        oracle_dsn=_str("ORACLE_DSN"),
        oracle_port=int_env("ORACLE_PORT", 1521),
        oracle_schema=_str("ORACLE_SCHEMA"),
        oracle_table=_str("ORACLE_TABLE", "AI_REQUEST_USAGE"),
        oracle_pool_min=int_env("ORACLE_POOL_MIN", 1),
        oracle_pool_max=int_env("ORACLE_POOL_MAX", 4),
        usage_retention_days=int_env("USAGE_RETENTION_DAYS", 90),
        record_non_2xx=bool_env("RECORD_NON_2XX", False),
        usage_pending_max_mb=int_env("USAGE_PENDING_MAX_MB", 100),
        admin_password=os.environ.get("ADMIN_PASSWORD", "") or "",
        admin_allowed_ips=_str("ADMIN_ALLOWED_IPS", "127.0.0.1/32,::1/128"),
        data_dir=_str("DATA_DIR", str(PROJECT_DIR / "data")),
        host=_str("PROXY_HOST", "127.0.0.1"),
        # Under IIS, httpPlatformHandler hands the port over in HTTP_PLATFORM_PORT.
        port=int(_str("HTTP_PLATFORM_PORT") or int_env("PROXY_PORT", 8787)),
        log_level=_str("LOG_LEVEL", "info").lower(),
        log_dir=_str("LOG_DIR", str(PROJECT_DIR / "logs")),
        log_retention_days=int_env("LOG_RETENTION_DAYS", 30),
        log_prompt_preview=int_env("LOG_PROMPT_PREVIEW", 512),
        log_bodies=bool_env("LOG_BODIES", False),
        log_forwarding_diagnostics=bool_env("LOG_FORWARDING_DIAGNOSTICS", False),
    )
