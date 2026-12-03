"""Security middleware: response headers and a small in-memory rate limiter.

SECURITY: rate limiting and security headers, kept apart from the routes (Single Responsibility).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from flask import Flask, Response, request

from app.api.errors import Problem

_API_CSP = "default-src 'none'; frame-ancestors 'none'"
_APP_CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"


class RateLimiter:
    """Fixed-window counter per client key. Single process only (fine for one local server)."""

    def __init__(self, limit: int, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window, self._clock = limit, window_seconds, clock
        self._hits: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> int | None:
        """Return None if allowed, otherwise the seconds until the window resets."""
        if self.limit <= 0:
            return None
        now = self._clock()
        with self._lock:
            started, count = self._hits.get(key, (now, 0))
            if now - started >= self.window:
                started, count = now, 0
            if count >= self.limit:
                return max(1, math.ceil(self.window - (now - started)))
            self._hits[key] = (started, count + 1)
            if len(self._hits) > 10_000:  # bound memory: drop expired windows
                self._hits = {k: v for k, v in self._hits.items() if now - v[0] < self.window}
            return None


def install_security(app: Flask, limiter: RateLimiter) -> None:
    """SECURITY: rate limit before each request; protective headers on every answer."""
    @app.before_request
    def _rate_limit() -> None:
        if not request.path.startswith("/api/"):
            return
        retry_after = limiter.check(request.remote_addr or "unknown")
        if retry_after is not None:
            raise Problem(
                429, "rate-limited", "Too many requests", f"Rate limit reached. Try again in {retry_after} seconds.",
                retry_after=retry_after,
            )

    @app.after_request
    def _headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.path.startswith("/api/"):
            response.headers["Content-Security-Policy"] = _API_CSP
            response.headers["Cache-Control"] = "no-store"
            if response.status_code == 429 and "retry_after" in (response.get_json(silent=True) or {}):
                response.headers["Retry-After"] = str(response.get_json()["retry_after"])
        else:
            response.headers["Content-Security-Policy"] = _APP_CSP
        return response
