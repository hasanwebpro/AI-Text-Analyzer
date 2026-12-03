"""The AI-likelihood score, a Gaussian Naive Bayes classifier written from first principles.

For each feature f_i we model "how common is this value?" in each group with a normal density
fitted to that group's training texts. Naive Bayes then assumes the features are independent given
the class, so the likelihoods multiply:

    P(A | f1..fk)  is proportional to  P(A) * prod_i P(f_i | A)

Working in log-odds turns the product into a sum, which is what makes every score explainable:

    log-odds(A | f) = log[P(A)/P(not A)]  +  sum_i  log[ p(f_i | A) / p(f_i | not A) ]
                      \\_____ prior _____/     \\______ evidence from feature i ______/

Each feature's term is its "weight of evidence": positive pushes towards AI, negative towards human.

ML STEP: model (the baseline named in the proposal).
STATS: Bayes' theorem with the independence assumption, Gaussian likelihoods, log-odds as a sum of evidence.
SOLID: Liskov Substitution (a LikelihoodModel: see classifiers/base.py).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import norm

# Safeguard, not part of textbook Naive Bayes: with unequal variances a Gaussian likelihood ratio grows
# without bound in the tails, so one extreme value could outvote all others. We cap each feature's
# contribution at +/- EVIDENCE_CAP nats (about 150:1 odds). The explanation reports when a cap applied.
EVIDENCE_CAP = 5.0
_MIN_STD = 1e-6
_MIN_ROWS_PER_CLASS = 2
_CLASSES = ("human", "ai")


@dataclass(frozen=True)
class GaussianParams:
    """Mean and standard deviation of one measurement in one group."""
    mean: float
    std: float


@dataclass(frozen=True)
class FeatureEvidence:
    """STATS: one measurement's part of a Naive Bayes explanation: z-scores, densities, likelihood ratio."""
    feature: str
    value: float
    human_mean: float
    human_std: float
    ai_mean: float
    ai_std: float
    human_z: float  # how many SDs the value is from the typical human text
    ai_z: float
    human_log_density: float
    ai_log_density: float
    raw_log_likelihood_ratio: float
    log_likelihood_ratio: float  # after the cap
    capped: bool
    direction: str  # "ai", "human" or "neutral"


@dataclass(frozen=True)
class Explanation:
    """STATS: Bayes' theorem written out: prior, evidence from each measurement, posterior."""
    prior_ai: float
    prior_log_odds: float
    contributions: tuple[FeatureEvidence, ...]
    posterior_log_odds: float
    probability_ai: float
    evidence_cap: float | None

    def to_dict(self) -> dict[str, Any]:
        """As a plain dictionary, for the JSON answer."""
        return asdict(self)


def _log_normal_pdf(x: float, mean: float, std: float) -> float:
    z = (x - mean) / std
    return -0.5 * z * z - math.log(std) - 0.5 * math.log(2 * math.pi)


def evidence_direction(llr: float) -> str:
    """Which way a log likelihood ratio points; very small ones count as neutral."""
    if abs(llr) < 0.05:
        return "neutral"
    return "ai" if llr > 0 else "human"


class GaussianNaiveBayes:
    """Fitted two-class (human vs AI) Gaussian Naive Bayes model."""

    def __init__(
        self,
        feature_names: Sequence[str],
        params: Mapping[str, Mapping[str, GaussianParams]],
        prior_ai: float,
        evidence_cap: float | None = EVIDENCE_CAP,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.params = {cls: dict(params[cls]) for cls in _CLASSES}
        self.prior_ai = prior_ai
        self.evidence_cap = evidence_cap

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(
        cls,
        feature_names: Sequence[str],
        human: np.ndarray,
        ai: np.ndarray,
        evidence_cap: float | None = EVIDENCE_CAP,
    ) -> GaussianNaiveBayes:
        """Estimate P(A) from group sizes and a mean/SD per feature per group."""
        human = np.asarray(human, dtype=float)
        ai = np.asarray(ai, dtype=float)
        if len(human) < _MIN_ROWS_PER_CLASS or len(ai) < _MIN_ROWS_PER_CLASS:
            raise ValueError(f"Each class needs at least {_MIN_ROWS_PER_CLASS} training rows.")
        if human.shape[1] != len(feature_names) or ai.shape[1] != len(feature_names):
            raise ValueError("Column count must match the number of feature names.")

        def per_feature(matrix: np.ndarray) -> dict[str, GaussianParams]:
            """Mean and sample standard deviation of every column."""
            return {
                name: GaussianParams(float(matrix[:, i].mean()), float(matrix[:, i].std(ddof=1)))
                for i, name in enumerate(feature_names)
            }

        prior_ai = len(ai) / (len(ai) + len(human))
        return cls(feature_names, {"human": per_feature(human), "ai": per_feature(ai)}, prior_ai, evidence_cap)

    # ------------------------------------------------------------------ scoring
    def explain(self, features: Mapping[str, float], prior_ai: float | None = None) -> Explanation:
        """Score one text and return every number that went into the score.

        Args:
            features: value for every feature name (a missing one raises ``KeyError``).
            prior_ai: optional override of P(A), e.g. to ask "what if only 10% of submissions are AI?".
        """
        prior = self.prior_ai if prior_ai is None else prior_ai
        if not 0.0 < prior < 1.0:
            raise ValueError("prior_ai must be strictly between 0 and 1.")

        contributions = []
        for name in self.feature_names:
            x = float(features[name])
            h, a = self.params["human"][name], self.params["ai"][name]
            h_std, a_std = max(h.std, _MIN_STD), max(a.std, _MIN_STD)
            h_log = _log_normal_pdf(x, h.mean, h_std)
            a_log = _log_normal_pdf(x, a.mean, a_std)
            raw = a_log - h_log
            capped_value = raw if self.evidence_cap is None else max(-self.evidence_cap, min(self.evidence_cap, raw))
            contributions.append(
                FeatureEvidence(
                    feature=name,
                    value=x,
                    human_mean=h.mean,
                    human_std=h.std,
                    ai_mean=a.mean,
                    ai_std=a.std,
                    human_z=(x - h.mean) / h_std,
                    ai_z=(x - a.mean) / a_std,
                    human_log_density=h_log,
                    ai_log_density=a_log,
                    raw_log_likelihood_ratio=raw,
                    log_likelihood_ratio=capped_value,
                    capped=capped_value != raw,
                    direction=evidence_direction(capped_value),
                )
            )

        # STATS: Bayes' theorem in log-odds form. Under the independence assumption the likelihood ratios multiply,
        # so their logarithms simply add to the prior log-odds.
        prior_log_odds = math.log(prior / (1.0 - prior))
        posterior_log_odds = prior_log_odds + sum(c.log_likelihood_ratio for c in contributions)
        return Explanation(
            prior_ai=prior,
            prior_log_odds=prior_log_odds,
            contributions=tuple(contributions),
            posterior_log_odds=posterior_log_odds,
            probability_ai=float(expit(posterior_log_odds)),
            evidence_cap=self.evidence_cap,
        )

    def log_odds(self, matrix: np.ndarray, prior_ai: float | None = None) -> np.ndarray:
        """Posterior log-odds for many rows at once (same maths as ``explain``, without the per-feature detail)."""
        x = np.atleast_2d(np.asarray(matrix, dtype=float))
        prior = self.prior_ai if prior_ai is None else prior_ai
        total = np.full(len(x), math.log(prior / (1.0 - prior)))
        for j, name in enumerate(self.feature_names):
            h, a = self.params["human"][name], self.params["ai"][name]
            llr = norm.logpdf(x[:, j], a.mean, max(a.std, _MIN_STD)) - norm.logpdf(x[:, j], h.mean, max(h.std, _MIN_STD))
            total += llr if self.evidence_cap is None else np.clip(llr, -self.evidence_cap, self.evidence_cap)
        return total

    # ------------------------------------------------------------------ model comparison
    @property
    def n_parameters(self) -> int:
        """Free parameters: a mean and a variance per feature per class, plus the prior."""
        return 2 * (2 * len(self.feature_names)) + 1

    def joint_log_likelihood(self, matrix: np.ndarray, labels: np.ndarray) -> float:
        """ln P(x, y) summed over rows, using the true (uncapped) normal densities. Used for AIC and BIC."""
        total = 0.0
        for row, label in zip(np.asarray(matrix, dtype=float), labels, strict=True):
            group = "ai" if label == 1 else "human"
            total += math.log(self.prior_ai if label == 1 else 1.0 - self.prior_ai)
            for name, x in zip(self.feature_names, row, strict=True):
                p = self.params[group][name]
                total += _log_normal_pdf(float(x), p.mean, max(p.std, _MIN_STD))
        return total

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        """The fitted numbers, as saved in the model file."""
        return {
            "feature_names": list(self.feature_names),
            "prior_ai": self.prior_ai,
            "evidence_cap": self.evidence_cap,
            "params": {
                cls_name: {f: asdict(p) for f, p in self.params[cls_name].items()} for cls_name in _CLASSES
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GaussianNaiveBayes:
        """Rebuilds the model from the saved numbers."""
        params = {
            cls_name: {f: GaussianParams(**p) for f, p in data["params"][cls_name].items()}
            for cls_name in _CLASSES
        }
        return cls(data["feature_names"], params, float(data["prior_ai"]), data.get("evidence_cap"))
