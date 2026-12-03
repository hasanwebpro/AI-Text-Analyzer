"""HTTP endpoints under /api/v1. Thin: parse, call a service, shape the response.

ML STEP: deployment (the web interface to the model).
SOLID: Single Responsibility: parse, call a service, shape the response.
"""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from app.analysis.bayes import bayes_posterior
from app.analysis.simulation import simulate_power, simulate_sampling_distribution
from app.api.errors import Problem, validation_problem
from app.api.schemas import (
    parse_analysis_request,
    parse_bayes_request,
    parse_power_request,
    parse_sampling_request,
    read_json_object,
)
from app.features.text_features import FEATURE_NAMES, TextTooShortError, tokenize_words
from app.services.analyzer import TextTooLongError
from app.services.extraction import UnreadableDocumentError, UnsupportedFileError, extract_document

api = Blueprint("api", __name__, url_prefix="/api/v1")


def _state() -> dict:
    return current_app.extensions["aita"]


def _require_model() -> None:
    if _state()["analyzer"] is None:
        raise Problem(
            503, "model-unavailable", "Model unavailable",
            "No trained model is loaded. Run `python scripts/train.py` in the backend folder, then restart the server.",
        )


@api.get("/health")
def health():
    """Is the server running, and is the model loaded?"""
    return jsonify({"status": "ok", "model_loaded": _state()["analyzer"] is not None})


@api.get("/model")
def model_report():
    """Every statistic the page shows, straight from model.json."""
    _require_model()
    return jsonify(_state()["store"].report())


@api.post("/analyses")
def create_analysis():
    """Scores one text: check the input, then ask the Analyzer."""
    text, prior_ai = parse_analysis_request(read_json_object())
    _require_model()
    try:
        result = _state()["analyzer"].analyze(text, prior_ai=prior_ai)
    except TextTooShortError as exc:
        raise Problem(
            422, "text-too-short", "Text too short",
            f"The text has {exc.word_count} words; at least {exc.min_words} are needed for the statistics to mean anything.",
            word_count=exc.word_count, min_words=exc.min_words,
        ) from exc
    except TextTooLongError as exc:
        raise Problem(
            422, "text-too-long", "Text too long",
            f"The text has {exc.length} characters; the limit is {exc.max_chars}.",
            length=exc.length, max_chars=exc.max_chars,
        ) from exc
    # Log sizes only: submitted text can be a student's private work and is never written to logs.
    current_app.logger.info("analysis words=%d p_ai=%.3f", result["word_count"], result["score"]["probability_ai"])
    return jsonify(result)


@api.post("/bayes-calculations")
def create_bayes_calculation():
    """The Bayes lab: P(A | F) from three probabilities."""
    p_f_a, p_f_not_a, prior = parse_bayes_request(read_json_object())
    try:
        return jsonify(bayes_posterior(p_f_a, p_f_not_a, prior).to_dict())
    except ValueError as exc:
        raise validation_problem("p_f_given_a", str(exc)) from exc


def _run_simulation(function, **kwargs):
    """Simulations check their own ranges; surface a range error as a normal validation problem."""
    try:
        return function(**kwargs)
    except ValueError as exc:
        raise validation_problem(str(exc).split()[0], str(exc)) from exc


@api.post("/simulations/power")
def create_power_simulation():
    """The p-value and power lab, answered by simulation."""
    params = parse_power_request(read_json_object())
    return jsonify(_run_simulation(simulate_power, **params))


@api.post("/simulations/sampling-distributions")
def create_sampling_distribution():
    """The central limit theorem lab: means of many samples of real measurement values."""
    params = parse_sampling_request(read_json_object(), FEATURE_NAMES)
    _require_model()
    values = _state()["store"].reference_samples(params["feature"], params["group"])
    result = _run_simulation(simulate_sampling_distribution, values=values, n=params["n"], trials=params["trials"], seed=params["seed"])
    return jsonify({**result, "feature": params["feature"], "group": params["group"]})


_MULTIPART_OVERHEAD = 65_536  # form boundaries and headers around the file bytes


@api.post("/extractions")
def create_extraction():
    """Turn an uploaded PDF or Word file into plain text. The file is read in memory and never stored."""
    settings = _state()["settings"]
    request.max_content_length = settings.max_upload_bytes + _MULTIPART_OVERHEAD
    if request.mimetype != "multipart/form-data":
        raise Problem(415, "unsupported-media-type", "Unsupported media type", "Send the file as multipart/form-data in a field named 'file'.")
    upload = request.files.get("file")
    if upload is None:
        raise validation_problem("file", "a PDF or Word file is required")

    data = upload.stream.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise Problem(413, "payload-too-large", "File too large", f"The file is larger than {settings.max_upload_bytes // 1_000_000} MB.")
    try:
        document = extract_document(data)
    except UnsupportedFileError as exc:
        raise Problem(415, "unsupported-media-type", "Unsupported file", str(exc)) from exc
    except UnreadableDocumentError as exc:
        raise Problem(422, "unreadable-document", "Cannot read this document", str(exc)) from exc

    if len(document.text) > settings.max_text_chars:
        raise Problem(
            422, "text-too-long", "Text too long",
            f"The document has {len(document.text):,} characters; the limit is {settings.max_text_chars:,}. Upload an excerpt.",
            length=len(document.text), max_chars=settings.max_text_chars,
        )
    current_app.logger.info("extraction kind=%s pages=%s chars=%d", document.kind, document.pages, len(document.text))
    return jsonify({
        "text": document.text,
        "kind": document.kind,
        "pages": document.pages,
        "word_count": len(tokenize_words(document.text)),
        "character_count": len(document.text),
    })
