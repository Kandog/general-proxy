"""Run with:  python -m govai_proxy

Locally this listens on PROXY_HOST:PROXY_PORT (127.0.0.1:8787). Under IIS,
web.config starts the same command and httpPlatformHandler passes the port in
HTTP_PLATFORM_PORT, which config.py picks up.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path

import uvicorn

from .app import create_app
from .config import load_settings

FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def setup_logging(settings) -> None:
    """Console plus logs/proxy.log (rotated daily, kept LOG_RETENTION_DAYS) and
    logs/proxy.err (errors only). A logs folder that cannot be written does not
    stop the proxy: it says so on stderr, which IIS captures."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        os.makedirs(settings.log_dir, exist_ok=True)
        info = logging.handlers.TimedRotatingFileHandler(
            os.path.join(settings.log_dir, "proxy.log"), when="midnight",
            backupCount=settings.log_retention_days, encoding="utf-8")
        err = logging.handlers.TimedRotatingFileHandler(
            os.path.join(settings.log_dir, "proxy.err"), when="midnight",
            backupCount=max(2, settings.log_retention_days // 5), encoding="utf-8")
        err.setLevel(logging.ERROR)
        handlers += [info, err]
    except OSError as exc:
        print(f"govai_proxy: file logging disabled ({type(exc).__name__}: {exc}); logging to stderr only",
              file=sys.stderr)
    formatter = logging.Formatter(FORMAT)
    for h in handlers:
        h.setFormatter(formatter)
    for name in ("govai_proxy", "AI"):  # "AI" is the usage store's logger (from the Router)
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.handlers = handlers
        logger.propagate = False


def main() -> None:
    settings = load_settings()
    setup_logging(settings)
    uvicorn.run(
        create_app(settings, config_path=Path(settings.data_dir) / "settings.json"),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        # Under IIS the only peer is IIS itself; client IPs come from X-Real-IP
        # (see security.py), so uvicorn must not rewrite addresses from headers.
        proxy_headers=False,
        timeout_keep_alive=75,
    )


if __name__ == "__main__":
    main()
