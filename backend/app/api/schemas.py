"""Request validation. Every value is type-checked before it reaches the statistics code.

SECURITY: every request value is type-checked at the boundary before it reaches the statistics.
"""

from __future__ import annotations

import math
from typing import Any

from flask import current_app, request
from werkzeug.exceptions import BadRequest

from app.api.errors import Problem, validation_problem


def read_json_object() -> dict[str, Any]:
    """SECURITY: accepts only a small JSON object."""
    # JSON bodies stay small; only the upload route is allowed a larger request.
    request.max_content_length = current_app.extensions["aita"]["settings"].max_content_length
    if not request.is_json:
        raise Problem(415, "unsupported-media-type", "Unsupported media type", "Send the body as application/json.")
    try:
        data = request.get_json()
    except BadRequest as exc:
        raise Problem(400, "malformed-request", "Malformed request", "The request body is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise validation_problem("body", "expected a JSON object")
    return data


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def parse_analysis_request(data: dict[str, Any]) -> tuple[str, float | None]:
    """SECURITY: the text must be a string; the optional prior must be a probability between 0 and 1."""
    text = data.get("text")
    if not isinstance(text, str):  # also rejects {"$gt": ""}-style operator objects, lists, numbers
        raise validation_problem("text", "must be a string")

    prior = None
    if "prior_ai" in data:
        prior = data["prior_ai"]
        if not _is_number(prior) or not 0.0 < prior < 1.0:
            raise validation_problem("prior_ai", "must be a number strictly between 0 and 1")
    return text, prior
