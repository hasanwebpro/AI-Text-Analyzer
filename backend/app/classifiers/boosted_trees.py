"""The scoring model: gradient-boosted decision trees, with an exactly additive explanation.

Why not Naive Bayes? Experiments on this project's data showed that one bell curve per class cannot describe a mixture of very
different kinds of writing (in abstracts AI sentences are much shorter than human ones; in finance answers they are longer). Trees can model
how a measurement's meaning depends on the others. The price is that the score is no longer a simple sum, so each measurement's
share is computed with **Shapley values** from cooperative game theory:

    the evidence of a measurement = its average marginal effect on the score when measurements are "added" one at a time,
    in random order, starting from a typical text.

By construction the evidence of all measurements adds up exactly to (this text's score) - (a typical text's score).

ML STEP: the model the app uses (gradient-boosted decision trees from scikit-learn).
STATS: Shapley values from game theory, estimated by sampling random orders.
SOLID: Single Responsibility (fit, score, explain, save); an ExplainableModel (classifiers/base.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


class BoostedModel:
    """Gradient-boosted decision trees, plus the "typical passage" used to explain them."""
    def __init__(self, feature_names: Sequence[str], estimator: HistGradientBoostingClassifier, baseline: np.ndarray) -> None:
        self.feature_names = tuple(feature_names)
        self._estimator = estimator
        self.baseline = np.asarray(baseline, dtype=float)

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(
        cls,
        feature_names: Sequence[str],
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        seed: int = 0,
        max_depth: int = 3,
        max_iter: int = 300,
        learning_rate: float = 0.1,
    ) -> BoostedModel:
        """Fit on passages. ``sample_weight`` lets every text count once however many passages it has."""
        x = np.asarray(x, dtype=float)
        estimator = HistGradientBoostingClassifier(
            max_depth=max_depth, max_iter=max_iter, learning_rate=learning_rate, early_stopping=False, random_state=seed
        )
        estimator.fit(x, np.asarray(y), sample_weight=sample_weight)
        return cls(feature_names, estimator, np.median(x, axis=0))  # the "typical text" the explanation starts from

    # ------------------------------------------------------------------ scoring
    def _check(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {x.shape[1]}.")
        return x

    def log_odds(self, x: np.ndarray) -> np.ndarray:
        """Log-odds that each row is AI-written."""
        return self._estimator.decision_function(self._check(x))

    @property
    def baseline_log_odds(self) -> float:
        """Log-odds of the typical passage (the median of every measurement)."""
        return float(self.log_odds(self.baseline[None, :])[0])

    def explain(self, x: np.ndarray, n_permutations: int = 64, seed: int = 0) -> np.ndarray:
        """Shapley evidence per feature for one row. Always sums exactly to ``log_odds(x) - baseline_log_odds``."""
        return self.explain_many(self._check(x)[:1], n_permutations, seed)[0]

    def explain_many(self, x: np.ndarray, n_permutations: int = 64, seed: int = 0, chunk_rows: int = 200_000) -> np.ndarray:
        """Shapley evidence per feature for every row of ``x``: an array of the same shape.

        Features are "switched on" one at a time, from the typical text to this row, in random orders (each order is
        also tried reversed, which cuts the sampling noise). A feature's evidence is its average effect on the score at
        the moment it is switched on. Each row's evidence sums exactly to ``log_odds(row) - baseline_log_odds``, because
        the steps of one order form a path from the baseline to the row.
        """
        x = self._check(x)
        n, k = x.shape
        rng = np.random.default_rng(seed)
        orders = np.array([rng.permutation(k) for _ in range(n_permutations)])
        orders = np.vstack([orders, orders[:, ::-1]])
        position = np.argsort(orders, axis=1)  # position[m, j]: the step at which order m switches feature j on
        on = (position[:, None, :] <= np.arange(k)[None, :, None]).reshape(-1, k)  # one row per (order, step)

        baseline_score = self.baseline_log_odds
        phi = np.empty((n, k))
        rows_per_passage = len(on)
        batch = max(1, chunk_rows // rows_per_passage)  # bounds the memory used at once
        for start in range(0, n, batch):
            block = x[start : start + batch]
            mixed = np.where(on[None, :, :], block[:, None, :], self.baseline[None, None, :])
            scores = self.log_odds(mixed.reshape(-1, k)).reshape(len(block), len(orders), k)
            before = np.concatenate([np.full((len(block), len(orders), 1), baseline_score), scores[:, :, :-1]], axis=2)
            gains = scores - before  # gains[b, m, s]: what step s of order m added, for row b
            by_feature = np.take_along_axis(gains, np.broadcast_to(position, gains.shape), axis=2)
            phi[start : start + batch] = by_feature.mean(axis=1)
        return phi

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Writes the trees to a joblib file, next to the JSON report."""
        joblib.dump({"feature_names": self.feature_names, "estimator": self._estimator, "baseline": self.baseline}, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> BoostedModel:
        """Only load model files this project wrote: they are Python pickles."""
        data = joblib.load(path)
        return cls(data["feature_names"], data["estimator"], data["baseline"])
