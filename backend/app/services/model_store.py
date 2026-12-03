"""Load and validate the trained model file.

ML STEP: deployment (loading the trained model).
SOLID: Single Responsibility (load and check the model files); the analyzer receives a ready store.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from app.classifiers.boosted_trees import BoostedModel
from app.evaluation.calibration import PlattCalibrator
from app.features.catalog import FEATURE_FAMILIES, FEATURE_INFO
from app.features.word_evidence import WordEvidence
from app.features.word_model import WordModel
from app.features.word_tables import WordTables
from app.inference.scoring import TextScorer
from app.model_files import SCHEMA_VERSION, boosted_model_path

_REQUIRED_KEYS = (
    "model", "boosted", "settings", "split", "calibration", "word_model", "word_evidence", "descriptive", "histograms", "hypothesis_tests",
    "model_comparison", "distribution_fits", "evaluation", "importance", "reference_samples",
)
# Needed to score texts or run simulations, but far too big to send to the browser.
_INTERNAL_KEYS = ("word_model", "word_evidence", "reference_samples")


class ModelNotAvailableError(RuntimeError):
    """The model file is missing, unreadable, or from an incompatible version."""


def _minor_version(version: str) -> tuple[str, str]:
    major, minor, *_ = version.split(".")
    return major, minor


class ModelStore:
    """The trained model, loaded into memory once."""
    def __init__(self, artifact: dict[str, Any], boosted: BoostedModel) -> None:
        self.artifact = artifact
        settings = artifact["settings"]
        self.min_words: int = int(settings["min_words"])
        self.model = boosted
        self.calibrator = PlattCalibrator.from_dict(artifact["calibration"])
        group_means = {n: (d["human"]["mean"], d["ai"]["mean"]) for n, d in artifact["descriptive"].items()}
        self.tables = WordTables(WordModel.from_dict(artifact["word_model"]), WordEvidence.from_dict(artifact["word_evidence"]))
        self.scorer = TextScorer(
            boosted, self.calibrator, self.tables, self.min_words, int(settings["passage_words"]),
            group_means, float(artifact["boosted"]["prior_ai"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> ModelStore:
        """Reads model.json and the trees; refuses a missing, damaged or outdated file with a clear message."""
        path = Path(path)
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ModelNotAvailableError(f"Model file not found: {path}. Run scripts/train.py first.") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelNotAvailableError(f"Model file could not be read: {path}") from exc

        if artifact.get("schema_version") != SCHEMA_VERSION:
            raise ModelNotAvailableError(
                f"Unsupported model schema version {artifact.get('schema_version')!r}; expected {SCHEMA_VERSION}. Retrain."
            )
        missing = [k for k in _REQUIRED_KEYS if k not in artifact]
        if missing:
            raise ModelNotAvailableError(f"Model file is missing sections: {missing}")
        trained_with = artifact.get("environment", {}).get("scikit_learn")  # absent in files written before it was recorded
        if trained_with and _minor_version(str(trained_with)) != _minor_version(sklearn.__version__):
            raise ModelNotAvailableError(
                f"The model was trained with scikit-learn {trained_with} but this environment has {sklearn.__version__}, and the trees can only be "
                f"read back by the version that wrote them. Install scikit-learn=={trained_with} or retrain with python scripts/train.py."
            )
        sidecar = boosted_model_path(path)
        try:
            return cls(artifact, BoostedModel.load(sidecar))
        except FileNotFoundError as exc:
            raise ModelNotAvailableError(f"The boosted model file is missing: {sidecar}. Run scripts/train.py again.") from exc
        except (KeyError, TypeError, ValueError, OSError, EOFError, AttributeError, ImportError) as exc:
            raise ModelNotAvailableError("Model file content is invalid.") from exc

    def reference_samples(self, feature: str, group: str) -> np.ndarray:
        """Saved values of one measurement for one group (for the sampling lab)."""
        return np.asarray(self.artifact["reference_samples"][feature][group], dtype=float)

    def report(self) -> dict[str, Any]:
        """Everything the page's statistics sections need: the artifact (minus bulky internals) plus feature descriptions."""
        public = {k: v for k, v in self.artifact.items() if k not in _INTERNAL_KEYS}
        words = self.artifact["word_evidence"]
        return {
            **public,
            "features": list(FEATURE_INFO),
            "feature_families": [{**family, "features": list(family["features"])} for family in FEATURE_FAMILIES],
            # the everyday-word table behind the "word evidence" measurement: small enough to show in full
            "word_table": {
                "rows": self.tables.evidence.table(),
                "other_evidence": words["other_evidence"],
                "human_total": words["human_total"],
                "ai_total": words["ai_total"],
                "min_share": words["min_share"],
                "kinds_of_writing": words["kinds_of_writing"],
            },
        }
