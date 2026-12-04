"""Failed-login limit per client IP, for /admin (IIS forwards the page without
limiting attempts, so the limit has to live here).

Only failures count: an admin who logs in correctly is never slowed down, and a
success clears that address's count. Memory is bounded."""

from __future__ import annotations

import threading
import time


class LoginThrottle:
    def __init__(self, max_attempts: int, window: float = 60.0, max_keys: int = 4096):
        self.max_attempts = max(0, int(max_attempts))
        self.window = window
        self.max_keys = max_keys
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allowed(self, key: str) -> bool:
        if not self.max_attempts:
            return True
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._failures.get(key, []) if now - t < self.window]
            self._failures[key] = recent
            return len(recent) < self.max_attempts

    def failed(self, key: str) -> None:
        if not self.max_attempts:
            return
        now = time.monotonic()
        with self._lock:
            if len(self._failures) >= self.max_keys and key not in self._failures:
                oldest = min(self._failures, key=lambda k: max(self._failures[k], default=0))
                self._failures.pop(oldest, None)
            self._failures.setdefault(key, []).append(now)

    def retry_after(self, key: str) -> int:
        now = time.monotonic()
        with self._lock:
            times = [t for t in self._failures.get(key, []) if now - t < self.window]
        return max(1, int(self.window - (now - min(times)))) if times else 0

    def success(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
