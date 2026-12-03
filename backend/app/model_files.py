"""The format of the saved model: the one thing training (which writes it) and serving (which reads it) must agree on.

SOLID: Dependency Inversion. The web app does not import the training code to learn where the model lives or what
version it has; both sides depend on this small shared contract instead.

A trained model is two files next to each other in ``backend/models/``:
    model.json    every number the app shows (statistics, word tables, accuracy), readable by a person
    model.joblib  the fitted boosted trees (a Python pickle, written by ``training`` and read by ``services``)
"""

from __future__ import annotations

from pathlib import Path

# Raise this whenever the layout of model.json changes, so an old file is refused instead of misread.
SCHEMA_VERSION = 4


def boosted_model_path(json_path: str | Path) -> Path:
    """Where the boosted trees sit relative to the JSON report: ``model.json`` -> ``model.joblib``."""
    return Path(json_path).with_suffix(".joblib")
