"""A challenger model: Gaussian classification with a full covariance matrix per class (QDA).

Naive Bayes assumes the features are independent, so it ignores their correlations. This model keeps them.
It has more parameters, so AIC/BIC and cross-validation decide whether the extra detail pays off.

ML STEP: model (challenger).
STATS: multivariate normal distribution, covariance matrices (quadratic discriminant analysis).
SOLID: Liskov Substitution (a LikelihoodModel: see classifiers/base.py).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import multivariate_normal

_RIDGE = 1e-6  # relative size of the stabiliser added to each covariance diagonal


class GaussianQDA:
    """STATS: one multivariate normal curve per group, so links between measurements are kept."""
    def __init__(self, feature_names: Sequence[str], means: dict[str, np.ndarray], covs: dict[str, np.ndarray], prior_ai: float) -> None:
        self.feature_names = tuple(feature_names)
        self._dist = {g: multivariate_normal(means[g], covs[g], allow_singular=True) for g in ("human", "ai")}
        self.prior_ai = prior_ai

    @classmethod
    def fit(cls, feature_names: Sequence[str], human: np.ndarray, ai: np.ndarray) -> GaussianQDA:
        """Estimates each group's mean vector and covariance matrix, and the share of AI texts."""
        human, ai = np.asarray(human, dtype=float), np.asarray(ai, dtype=float)
        if len(human) < 3 or len(ai) < 3:
            raise ValueError("Each class needs at least 3 rows.")
        covs, means = {}, {}
        for group, data in (("human", human), ("ai", ai)):
            cov = np.atleast_2d(np.cov(data, rowvar=False))
            cov = cov + np.eye(cov.shape[0]) * (_RIDGE * max(float(np.mean(np.diag(cov))), 1e-12) + 1e-12)
            covs[group], means[group] = cov, data.mean(axis=0)
        return cls(feature_names, means, covs, len(ai) / (len(ai) + len(human)))

    @property
    def n_parameters(self) -> int:
        """Means and covariances of both groups, plus the prior."""
        k = len(self.feature_names)
        return 2 * (k + k * (k + 1) // 2) + 1

    def log_odds(self, matrix: np.ndarray) -> np.ndarray:
        """ln p(x | AI) - ln p(x | human), plus the prior log-odds (Bayes' theorem)."""
        x = np.atleast_2d(np.asarray(matrix, dtype=float))
        prior = math.log(self.prior_ai / (1 - self.prior_ai))
        return np.atleast_1d(self._dist["ai"].logpdf(x) - self._dist["human"].logpdf(x)) + prior

    def joint_log_likelihood(self, matrix: np.ndarray, labels: np.ndarray) -> float:
        """Sum of ln P(x, label) over the rows (used by AIC and BIC)."""
        x, y = np.atleast_2d(np.asarray(matrix, dtype=float)), np.asarray(labels)
        ai = np.atleast_1d(self._dist["ai"].logpdf(x)) + math.log(self.prior_ai)
        human = np.atleast_1d(self._dist["human"].logpdf(x)) + math.log(1 - self.prior_ai)
        return float(np.where(y == 1, ai, human).sum())
