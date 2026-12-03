"""Calibration: do probabilities mean what they say?

A calibrated "80%" is right about 80% of the time. Naive Bayes is usually overconfident because it treats
correlated features as independent. Platt scaling repairs this with a two-number logistic fit:

    calibrated log-odds = slope * raw log-odds + intercept

The two numbers are chosen by maximum likelihood on predictions the model made for texts it had not
studied (cross-validation), so the repair is not graded on its own homework.

ML STEP: calibration.
STATS: logistic regression on one score (Platt scaling), maximum likelihood, Brier score,
log loss, reliability bins, expected calibration error.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

_EPS = 1e-12
_RIDGE = 1e-4  # tiny pull toward 0 so perfectly separable scores still give a finite fit


class PlattCalibrator:
    """STATS: turns a raw score into an honest probability: sigmoid(slope x log-odds + intercept)."""
    def __init__(self, slope: float = 1.0, intercept: float = 0.0) -> None:
        self.slope = float(slope)
        self.intercept = float(intercept)

    @classmethod
    def fit(cls, log_odds: np.ndarray, labels: np.ndarray) -> PlattCalibrator:
        """Maximum likelihood for the slope and intercept (with a tiny ridge penalty)."""
        x, y = np.asarray(log_odds, dtype=float), np.asarray(labels, dtype=float)

        def loss(theta: np.ndarray) -> float:
            """Average negative log-likelihood of a logistic model, plus the penalty."""
            z = theta[0] * x + theta[1]
            nll = np.mean(np.logaddexp(0, z) - y * z)  # mean negative log-likelihood of a logistic model
            return float(nll + 0.5 * _RIDGE * float(theta @ theta))

        result = minimize(loss, x0=np.array([1.0, 0.0]), method="BFGS")
        return cls(result.x[0], result.x[1])

    def apply(self, log_odds: np.ndarray) -> np.ndarray:
        """Calibrated log-odds."""
        return self.slope * np.asarray(log_odds, dtype=float) + self.intercept

    def probability(self, log_odds: np.ndarray) -> np.ndarray:
        """Calibrated probability of AI."""
        return expit(self.apply(log_odds))

    def to_dict(self) -> dict[str, float]:
        """As saved in the model file."""
        return {"slope": self.slope, "intercept": self.intercept}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlattCalibrator:
        """Loaded from the model file."""
        return cls(float(data["slope"]), float(data["intercept"]))


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared gap between the probability and what happened (0 is perfect)."""
    return float(np.mean((np.asarray(probabilities, dtype=float) - np.asarray(labels, dtype=float)) ** 2))


def log_loss(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood: heavily punishes confident wrong answers."""
    p = np.clip(np.asarray(probabilities, dtype=float), _EPS, 1 - _EPS)
    y = np.asarray(labels, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_bins(probabilities: np.ndarray, labels: np.ndarray, edges: np.ndarray | None = None) -> list[dict[str, Any]]:
    """For each probability range: how many texts, the mean predicted probability, and the share really AI."""
    p, y = np.asarray(probabilities, dtype=float), np.asarray(labels, dtype=float)
    edges = np.linspace(0, 1, 11) if edges is None else np.asarray(edges, dtype=float)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        mask = which == i
        rows.append({
            "low": float(edges[i]),
            "high": float(edges[i + 1]),
            "count": int(mask.sum()),
            "mean_predicted": float(p[mask].mean()) if mask.any() else None,
            "observed": float(y[mask].mean()) if mask.any() else None,
        })
    return rows


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Average gap between predicted and observed frequency, weighted by how many texts fall in each bin."""
    bins = reliability_bins(probabilities, labels)
    n = sum(b["count"] for b in bins)
    return float(sum(b["count"] / n * abs(b["mean_predicted"] - b["observed"]) for b in bins if b["count"]))
