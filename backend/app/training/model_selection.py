"""ML STEP: model selection. Compare candidate classifiers fairly, by cross-validation on the study texts only.

Candidates: Gaussian Naive Bayes (the proposal's model and the baseline), a full-covariance Gaussian (QDA), and the
gradient-boosted trees the app uses.

STATS: k-fold cross-validation, accuracy, AUC, log loss, Brier score, AIC and BIC.

SOLID: Open/Closed. Each candidate is one "trainer" function in ``TRAINERS``. To try a new classifier, add one function
that returns anything with ``log_odds`` (see classifiers/base.py); the cross-validation loop does not change.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit

from app.classifiers.base import LikelihoodModel, LogOddsModel
from app.classifiers.boosted_trees import BoostedModel
from app.classifiers.gaussian_qda import GaussianQDA
from app.classifiers.naive_bayes import GaussianNaiveBayes
from app.evaluation.calibration import brier_score, log_loss
from app.evaluation.metrics import auc
from app.features.text_features import FEATURE_NAMES
from app.training.study_set import passage_training_set


@dataclass(frozen=True)
class FoldData:
    """Everything a trainer may use to fit on the study texts outside one fold."""

    x: np.ndarray  # one random passage per study text
    y: np.ndarray  # its label: 0 human, 1 AI
    matrices: list[np.ndarray]  # every passage of every study text
    kinds: np.ndarray  # kind of writing of each text
    fit: np.ndarray  # True for the texts to learn from
    seed: int
    boost: Mapping[str, Any]


def _fit_naive_bayes(fold: FoldData) -> LogOddsModel:
    return GaussianNaiveBayes.fit(FEATURE_NAMES, fold.x[fold.fit & (fold.y == 0)], fold.x[fold.fit & (fold.y == 1)])


def _fit_full_gaussian(fold: FoldData) -> LogOddsModel:
    return GaussianQDA.fit(FEATURE_NAMES, fold.x[fold.fit & (fold.y == 0)], fold.x[fold.fit & (fold.y == 1)])


def _fit_boosted_trees(fold: FoldData) -> LogOddsModel:
    px, py, pw = passage_training_set(fold.matrices, fold.y, np.flatnonzero(fold.fit), fold.kinds)
    return BoostedModel.fit(FEATURE_NAMES, px, py, pw, seed=fold.seed, **fold.boost)


# Result key -> how to fit that candidate. Order matters only for readability.
TRAINERS: dict[str, Callable[[FoldData], LogOddsModel]] = {
    "nb_text": _fit_naive_bayes,
    "qda_text": _fit_full_gaussian,
    "boosted_text": _fit_boosted_trees,
}


def mean_by_text(scores: np.ndarray, matrices: list[np.ndarray], texts: np.ndarray) -> np.ndarray:
    """Average each text's passage scores (how the app scores a pasted text)."""
    counts = np.array([len(matrices[i]) for i in texts])
    return np.add.reduceat(scores, np.r_[0, np.cumsum(counts)[:-1]]) / counts


def cross_validated_log_odds(
    x: np.ndarray, y: np.ndarray, matrices: list[np.ndarray], kinds: np.ndarray, fold_of: np.ndarray, seed: int, boost: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Out-of-fold scores: each text is scored by models that never saw it.

    Returns, per study text, one score per entry of ``TRAINERS``: the mean over the text's passages.
    """
    out = {key: np.zeros(len(y)) for key in TRAINERS}
    for f in np.unique(fold_of):
        fit, held = fold_of != f, fold_of == f
        fold = FoldData(x, y, matrices, kinds, fit, seed + int(f), boost)
        held_texts = np.flatnonzero(held)
        held_x = np.vstack([matrices[i] for i in held_texts])
        for key, train in TRAINERS.items():
            out[key][held_texts] = mean_by_text(train(fold).log_odds(held_x), matrices, held_texts)
    return out


def score_metrics(log_odds: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """STATS: accuracy at 50%, AUC, log loss and Brier score of a set of log-odds."""
    p = expit(log_odds)
    return {"accuracy": float(((log_odds >= 0).astype(int) == y).mean()), "auc": auc(y, log_odds),
            "log_loss": log_loss(p, y), "brier": brier_score(p, y)}


def model_comparison(
    nb: LikelihoodModel, qda: LikelihoodModel, x: np.ndarray, y: np.ndarray, cv: Mapping[str, np.ndarray], folds: int,
    boost: Mapping[str, Any],
) -> dict[str, Any]:
    """The three candidates side by side, all scored by cross-validation on whole texts.

    STATS: AIC and BIC need a likelihood, so they exist only for the two Gaussian models (interface segregation:
    the trees are never asked for something they cannot give).
    """
    n = len(y)
    out: dict[str, Any] = {"cv_folds": folds, "level": "whole texts"}
    for name, model, oof in (("naive_bayes", nb, cv["nb_text"]), ("qda", qda, cv["qda_text"])):
        ll = model.joint_log_likelihood(x, y)
        k = model.n_parameters
        m = score_metrics(oof, y)
        out[name] = {"n_parameters": k, "log_likelihood": ll, "aic": 2 * k - 2 * ll, "bic": k * float(np.log(n)) - 2 * ll,
                     "cv_accuracy": m["accuracy"], "cv_auc": m["auc"], "cv_log_loss": m["log_loss"], "cv_brier": m["brier"]}
    m = score_metrics(cv["boosted_text"], y)
    out["boosted"] = {"n_trees": boost["max_iter"], "max_depth": boost["max_depth"],
                      "cv_accuracy": m["accuracy"], "cv_auc": m["auc"], "cv_log_loss": m["log_loss"], "cv_brier": m["brier"]}
    return out
