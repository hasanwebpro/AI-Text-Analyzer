"""Errors as RFC 9457 problem details (Content-Type: application/problem+json).

Every error type has a stable URI under ERROR_BASE; the catalogue is documented in docs/API.md.

SOLID: Single Responsibility: one place turns errors into HTTP responses.
"""

from __future__ import annotations

from typing import Any

from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException

ERROR_BASE = "https://ai-text-analyzer.local/errors/"

_HTTP_SLUGS = {
    400: ("malformed-request", "Malformed request"),
    404: ("not-found", "Not found"),
    405: ("method-not-allowed", "Method not allowed"),
    413: ("payload-too-large", "Payload too large"),
    415: ("unsupported-media-type", "Unsupported media type"),
}


class Problem(Exception):
    """An error the API deliberately reports to the client."""

    def __init__(self, status: int, slug: str, title: str, detail: str, **extra: Any) -> None:
        super().__init__(detail)
        self.status, self.slug, self.title, self.detail, self.extra = status, slug, title, detail, extra


def validation_problem(field: str, message: str) -> Problem:
    """A "422 invalid input" error that names the wrong field (the caller raises it)."""
    return Problem(
        422,
        "validation-error",
        "Validation error",
        f"The '{field}' field is invalid: {message}",
        errors=[{"field": field, "message": message}],
    )


def _problem_response(status: int, slug: str, title: str, detail: str, extra: dict[str, Any] | None = None) -> Response:
    body = {"type": ERROR_BASE + slug, "title": title, "status": status, "detail": detail, "instance": request.path}
    body.update(extra or {})
    response = jsonify(body)
    response.status_code = status
    response.headers["Content-Type"] = "application/problem+json"
    return response


def register_error_handlers(app: Flask) -> None:
    """SECURITY: every error becomes the same small JSON answer, with no internal details."""
    @app.errorhandler(Problem)
    def _handle_problem(exc: Problem) -> Response:
        return _problem_response(exc.status, exc.slug, exc.title, exc.detail, exc.extra)

    @app.errorhandler(HTTPException)
    def _handle_http(exc: HTTPException) -> Response:
        status = exc.code or 500
        slug, title = _HTTP_SLUGS.get(status, ("http-error", exc.name))
        fallback = _spa_fallback(app, status)
        if fallback is not None:
            return fallback
        return _problem_response(status, slug, title, exc.description or title)

    @app.errorhandler(Exception)
    def _handle_unexpected(exc: Exception) -> Response:
        # Details go to the server log only; the client gets a generic message (no stack traces, no input).
        app.logger.exception("Unhandled error on %s %s", request.method, request.path)
        return _problem_response(500, "internal-error", "Internal error", "Something went wrong on our side.")


def _spa_fallback(app: Flask, status: int) -> Response | None:
    """Serve the React app for unknown non-API GET paths so client-side routes survive a refresh."""
    dist = app.config.get("FRONTEND_DIST")
    if status != 404 or dist is None or request.method != "GET" or request.path.startswith("/api/"):
        return None
    from flask import send_from_directory

    candidate = (dist / request.path.lstrip("/")).resolve()
    if request.path != "/" and candidate.is_file() and dist.resolve() in candidate.parents:
        return send_from_directory(dist, request.path.lstrip("/"))
    return send_from_directory(dist, "index.html")
