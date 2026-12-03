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


def parse_bayes_request(data: dict[str, Any]) -> tuple[float, float, float]:
    """SECURITY: three probabilities, each between 0 and 1."""
    values = []
    for field in ("p_f_given_a", "p_f_given_not_a", "prior_a"):
        value = data.get(field)
        if not _is_number(value) or not 0.0 <= value <= 1.0:
            raise validation_problem(field, "must be a number between 0 and 1")
        values.append(float(value))
    return values[0], values[1], values[2]


def _integer(data: dict[str, Any], field: str, default: int | None = None) -> int:
    value = data.get(field, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise validation_problem(field, "must be a whole number")
    return value


def _decimal(data: dict[str, Any], field: str, default: float | None = None) -> float:
    value = data.get(field, default)
    if not _is_number(value):
        raise validation_problem(field, "must be a number")
    return float(value)


def parse_power_request(data: dict[str, Any]) -> dict[str, Any]:
    """SECURITY: checks the types of the power-lab settings (the simulation checks their ranges)."""
    return {
        "effect_size": _decimal(data, "effect_size"),
        "n_per_group": _integer(data, "n_per_group"),
        "alpha": _decimal(data, "alpha", 0.05),
        "trials": _integer(data, "trials", 1000),
        "seed": _integer(data, "seed", 1),
    }


def parse_sampling_request(data: dict[str, Any], features: tuple[str, ...]) -> dict[str, Any]:
    """SECURITY: only a known measurement and group, with whole-number sample sizes."""
    feature, group = data.get("feature"), data.get("group")
    if feature not in features:
        raise validation_problem("feature", f"must be one of {list(features)}")
    if group not in ("human", "ai"):
        raise validation_problem("group", "must be 'human' or 'ai'")
    return {
        "feature": feature,
        "group": group,
        "n": _integer(data, "n"),
        "trials": _integer(data, "trials", 1000),
        "seed": _integer(data, "seed", 1),
    }
