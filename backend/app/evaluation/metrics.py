"""Judge the classifier on texts it has never seen. Positive class = AI (label 1).

ML STEP: evaluation.
STATS: confusion matrix, accuracy, precision, recall, F1, Wilson score interval, ROC curve,
AUC (the Mann-Whitney statistic), percentile bootstrap.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import rankdata

_Z_95 = 1.959963984540054  # 97.5th percentile of the standard normal


@dataclass(frozen=True)
class Evaluation:
    """STATS: confusion-matrix counts and the rates calculated from them."""
    true_positive: int  # AI text correctly flagged as AI
    false_negative: int  # AI text missed (called human)
    true_negative: int  # human text correctly called human
    false_positive: int  # human text wrongly flagged as AI (the costly error when accusing people)
    accuracy: float
    accuracy_ci_low: float
    accuracy_ci_high: float
    precision: float  # of texts we flagged AI, the share that really are AI
    recall: float  # of the real AI texts, the share we caught
    f1: float

    def to_dict(self) -> dict[str, float | int]:
        """As a plain dictionary, for the model file."""
        return asdict(self)


def wilson_interval(successes: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (better behaved than the plain normal interval)."""
    if n <= 0:
        raise ValueError("n must be positive.")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate(y_true: Sequence[int], y_pred: Sequence[int]) -> Evaluation:
    """Compares the true labels with the predictions (1 means AI)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty set.")

    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 1)

    n = len(y_true)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    low, high = wilson_interval(tp + tn, n)
    return Evaluation(
        true_positive=tp,
        false_negative=fn,
        true_negative=tn,
        false_positive=fp,
        accuracy=(tp + tn) / n,
        accuracy_ci_low=low,
        accuracy_ci_high=high,
        precision=precision,
        recall=recall,
        f1=_ratio(2 * precision * recall, precision + recall) if (precision + recall) else 0.0,
    )


def auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve = P(a random AI text scores higher than a random human text).

    Computed from ranks (the Mann-Whitney U statistic); tied scores count half.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs at least one text from each class.")
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(y_true: Sequence[int], scores: Sequence[float], max_points: int = 100) -> tuple[list[float], list[float]]:
    """False-positive rate and true-positive rate as the decision threshold sweeps from high to low."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]  # last index of each distinct score
    tps = np.cumsum(y_sorted == 1)[distinct]
    fps = np.cumsum(y_sorted == 0)[distinct]
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    if len(fpr) > max_points:
        keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr, tpr = fpr[keep], tpr[keep]
    return fpr.tolist(), tpr.tolist()


def bootstrap_interval(
    statistic: Callable[[np.ndarray, np.ndarray], float],
    y_true: Sequence[int],
    scores: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap: re-draw the test set with replacement many times and look at the spread of the statistic."""
    y, s = np.asarray(y_true), np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):  # a resample needs both classes
            values.append(statistic(y[idx], s[idx]))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
