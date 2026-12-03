"""ML STEP: final evaluation on the held-out test texts, which no earlier step has seen.

Test texts are scored exactly as the web app scores a pasted text, then judged as whole texts, as passages of equal
length, per kind of writing, and once more by models that never studied that kind.

STATS: confusion matrix, accuracy, precision, recall, specificity, balanced accuracy, ROC curve and AUC with a
bootstrap interval, calibration, permutation importance, leave-one-kind-out validation.

SOLID: Single Responsibility. This module only judges; it never changes the model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit

from app.classifiers.base import LogOddsModel
from app.classifiers.boosted_trees import BoostedModel
from app.evaluation.calibration import PlattCalibrator, brier_score, expected_calibration_error, log_loss
from app.evaluation.metrics import auc, bootstrap_interval, evaluate, roc_curve
from app.features.text_features import FEATURE_NAMES
from app.inference.scoring import TextScorer
from app.training.model_selection import score_metrics
from app.training.split import assign_folds
from app.training.study_set import StudyPassages, learn_tables, measure, passage_training_set

IMPORTANCE_REPEATS = 3


@dataclass(frozen=True)
class HeldOutScores:
    """What the model said about every held-out text and every one of its passages."""

    y_text: np.ndarray
    raw_text: np.ndarray  # mean passage log-odds, before calibration
    p_text: np.ndarray  # calibrated probability of AI
    kind_text: np.ndarray
    passage_x: np.ndarray
    passage_y: np.ndarray
    passage_len: np.ndarray
    passage_raw: np.ndarray


def score_test_texts(scorer: TextScorer, texts: Sequence[str], labels: np.ndarray, kinds: np.ndarray, test_idx: np.ndarray) -> HeldOutScores:
    """Score every held-out text once, collecting text-level and passage-level results."""
    y_text, raw_text, p_text, kind_text = [], [], [], []
    passage_x, passage_y, passage_len, passage_raw = [], [], [], []
    for i in test_idx:
        s = scorer.score(texts[i], explain=False)
        y_text.append(labels[i])
        kind_text.append(kinds[i])
        raw_text.append(s.raw_log_odds)
        p_text.append(s.probability_ai)
        for ps in s.passages:
            passage_x.append([ps.features[n] for n in FEATURE_NAMES])
            passage_y.append(labels[i])
            passage_len.append(ps.word_count)
            passage_raw.append(ps.raw_log_odds)
    return HeldOutScores(
        np.array(y_text), np.array(raw_text), np.array(p_text), np.array(kind_text),
        np.array(passage_x), np.array(passage_y), np.array(passage_len), np.array(passage_raw),
    )


def evaluation_block(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Confusion matrix, rates, ROC curve and AUC with a bootstrap 95% interval, for probabilities ``p``."""
    e = evaluate(y.tolist(), (p >= 0.5).astype(int).tolist())
    specificity = e.true_negative / max(e.true_negative + e.false_positive, 1)
    low, high = bootstrap_interval(auc, y, p, n_boot=n_boot, seed=seed)
    fpr, tpr = roc_curve(y, p)
    return {
        "n": int(len(y)), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
        "confusion": e.to_dict(), "recall": e.recall, "specificity": specificity,
        "balanced_accuracy": (e.recall + specificity) / 2,
        "auc": auc(y, p), "auc_ci_low": low, "auc_ci_high": high, "roc": {"fpr": fpr, "tpr": tpr},
    }


def source_summary(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Held-out results for one kind of writing (None for the AUC if only one class is present)."""
    e = evaluate(y.tolist(), (p >= 0.5).astype(int).tolist())
    specificity = e.true_negative / max(e.true_negative + e.false_positive, 1)
    both = 0 < int(y.sum()) < len(y)
    return {
        "n": int(len(y)), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
        "accuracy": e.accuracy, "recall": e.recall, "specificity": specificity,
        "balanced_accuracy": (e.recall + specificity) / 2, "auc": auc(y, p) if both else None,
    }


def calibration_scores(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """STATS: how well probabilities match reality: log loss, Brier score, expected calibration error."""
    return {"log_loss": log_loss(p, y), "brier": brier_score(p, y), "ece": expected_calibration_error(p, y)}


def permutation_importance(model: LogOddsModel, x: np.ndarray, y: np.ndarray, seed: int) -> dict[str, Any]:
    """STATS: how much does the model rely on each measurement? Shuffle that column among the test passages (which
    breaks its link with the label but keeps its distribution) and see how far the AUC falls."""
    rng = np.random.default_rng(seed)
    baseline = score_metrics(model.log_odds(x), y)
    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        scrambled = []
        for _ in range(IMPORTANCE_REPEATS):
            xs = x.copy()
            xs[:, j] = rng.permutation(xs[:, j])
            scrambled.append(score_metrics(model.log_odds(xs), y))
        accuracy, area = float(np.mean([m["accuracy"] for m in scrambled])), float(np.mean([m["auc"] for m in scrambled]))
        rows.append({"feature": name, "accuracy": accuracy, "auc": area, "auc_drop": baseline["auc"] - area})
    return {"method": "permutation", "repeats": IMPORTANCE_REPEATS, "baseline": baseline, "rows": rows}


def unseen_kind_evaluation(
    passages: StudyPassages, y: np.ndarray, study_kinds: np.ndarray, texts: Sequence[str], labels: np.ndarray, kinds: np.ndarray,
    test_idx: np.ndarray, kind_names: Sequence[str], boost: Mapping[str, Any], settings: Mapping[str, Any],
) -> dict[str, Any]:
    """STATS: leave-one-group-out validation. For each kind of writing, learn everything (word tables and model) from
    the OTHER kinds only, then score that kind's held-out texts. It answers "how well would this work on writing unlike
    anything in the study set?", which is the situation of any text a user pastes."""
    out: dict[str, Any] = {}
    for name in kind_names:
        members = np.flatnonzero(study_kinds != name)
        held = np.array([i for i in test_idx if kinds[i] == name], dtype=int)
        if len(held) == 0 or len(np.unique(y[members])) < 2:
            continue
        fold_of = assign_folds(y[members], settings["cv_folds"], settings["seed"])
        tables, by_fold = learn_tables(passages, y, study_kinds, members, fold_of, settings["cv_folds"], settings["vocabulary_min_share"])
        matrices = [measure(passages, i, tables.frequency, by_fold[f]) for i, f in zip(members, fold_of, strict=True)]
        px, py, pw = passage_training_set(matrices, y[members], np.arange(len(members)), study_kinds[members])
        model = BoostedModel.fit(FEATURE_NAMES, px, py, pw, seed=settings["seed"], **boost)
        scorer = TextScorer(model, PlattCalibrator(1.0, 0.0), tables, settings["min_words"], settings["passage_words"], {}, 0.5)
        raw = np.array([scorer.score(texts[i], explain=False).raw_log_odds for i in held])
        out[name] = {**source_summary(labels[held], expit(raw)), "study_texts": int(len(members))}
    return out
