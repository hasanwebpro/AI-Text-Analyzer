"""The whole method as one reproducible function: ``train`` returns a JSON-ready artifact.

This file is the table of contents of the machine-learning lifecycle; each step lives in its own module:

    ML step                              module
    1. split (before learning anything)  training/split.py          stratified random split, cross-validation folds
    2. feature engineering               training/study_set.py      passages, 18 measurements, word tables (cross-fitted)
    3. exploratory data analysis         training/describe.py       descriptives, tests, Bayes, distributions
    4. model selection                   training/model_selection.py  Naive Bayes vs full Gaussian vs boosted trees
    5. training + calibration            (below)                    final boosted trees, Platt scaling
    6. final evaluation                  training/holdout.py        held-out test texts, unseen kinds, importance

(Collecting and cleaning the data happens before, in preprocessing/.)

The artifact holds every statistic the web app shows, so a teacher can open model.json and see which numbers the score
is built from. The boosted trees themselves are returned separately (they are saved next to the JSON).

SOLID: Single Responsibility. This module only orchestrates; it computes nothing itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit

from app.classifiers.boosted_trees import BoostedModel
from app.classifiers.gaussian_qda import GaussianQDA
from app.classifiers.naive_bayes import GaussianNaiveBayes
from app.evaluation.calibration import PlattCalibrator, reliability_bins
from app.features.passages import DEFAULT_PASSAGE_WORDS
from app.features.text_features import FEATURE_NAMES
from app.features.word_evidence import DEFAULT_MIN_SHARE
from app.inference.scoring import TextScorer
from app.model_files import SCHEMA_VERSION
from app.training import describe as eda
from app.training.holdout import (
    calibration_scores,
    evaluation_block,
    permutation_importance,
    score_test_texts,
    source_summary,
    unseen_kind_evaluation,
)
from app.training.model_selection import cross_validated_log_odds, model_comparison
from app.training.split import assign_folds, stratified_split
from app.training.study_set import learn_tables, measure, one_passage_per_text, passage_training_set, read_passages

# Depth 5 beat depth 3 by 2.8 points of accuracy (87.4% vs 84.6%) on nine kinds of writing without hurting the never-studied results; more trees did not help.
DEFAULT_BOOST_DEPTH = 5


def train(df: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
    """Like ``train_with_model`` but returns only the JSON-ready artifact."""
    return train_with_model(df, **kwargs)[0]


def train_with_model(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.2,
    min_words: int = 20,
    passage_words: int = DEFAULT_PASSAGE_WORDS,
    band: tuple[int, int] = (40, 60),
    cv_folds: int = 5,
    n_boot: int = 1000,
    boost_iterations: int = 300,
    boost_depth: int = DEFAULT_BOOST_DEPTH,
    vocabulary_min_share: float = DEFAULT_MIN_SHARE,
    source: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], BoostedModel]:
    """Learn from a random 80% of the texts and report everything on the held-out 20%. Returns (artifact, boosted model)."""
    if df["label"].nunique() < 2:
        raise ValueError("The dataset must contain both human (0) and AI (1) texts.")

    settings = {"seed": seed, "test_size": test_size, "min_words": min_words, "passage_words": passage_words, "band": list(band),
                "cv_folds": cv_folds, "n_boot": n_boot, "boost_iterations": boost_iterations, "boost_depth": boost_depth,
                "vocabulary_min_share": vocabulary_min_share}

    # ---- step 1: split, stratified by (kind of writing x human/AI), before anything is learned
    texts, labels = df["text"].tolist(), df["label"].to_numpy()
    kinds = np.array(df["source"].tolist() if "source" in df.columns else ["all"] * len(df))
    kind_names = sorted(set(kinds.tolist()))
    strata = np.array([kind_names.index(s) for s in kinds]) * 2 + labels
    train_idx, test_idx = stratified_split(labels, test_size, seed, strata=strata)
    y, study_kinds = labels[train_idx], kinds[train_idx]

    # ---- step 2: measure the study texts; each text's word evidence comes from a table that never counted it
    passages = read_passages(texts, train_idx, passage_words, min_words)
    everyone = np.arange(len(train_idx))
    fold_of = assign_folds(y, cv_folds, seed)
    tables, evidence_by_fold = learn_tables(passages, y, study_kinds, everyone, fold_of, cv_folds, vocabulary_min_share)
    matrices = [measure(passages, i, tables.frequency, evidence_by_fold[fold_of[i]]) for i in everyone]

    # ---- step 3: one random passage per text for description and tests (independent observations)
    x, passage_wc = one_passage_per_text(matrices, passages.lengths, np.random.default_rng(seed))
    by_group = {"human": x[y == 0], "ai": x[y == 1]}
    train_x = {n: {g: by_group[g][:, j] for g in eda.GROUPS} for j, n in enumerate(FEATURE_NAMES)}
    prior_ai = float((y == 1).mean())

    # ---- step 4: compare candidate models by cross-validation
    nb = GaussianNaiveBayes.fit(FEATURE_NAMES, by_group["human"], by_group["ai"])
    qda = GaussianQDA.fit(FEATURE_NAMES, by_group["human"], by_group["ai"])
    boost = {"max_depth": boost_depth, "max_iter": boost_iterations, "learning_rate": 0.1}
    cv = cross_validated_log_odds(x, y, matrices, study_kinds, fold_of, seed, boost)

    # ---- step 5: fit the final trees on every study passage, then calibrate on the out-of-fold scores
    px, py, pw = passage_training_set(matrices, y, everyone, study_kinds)  # weighted so each kind x group counts equally
    boosted = BoostedModel.fit(FEATURE_NAMES, px, py, pw, seed=seed, **boost)
    calibrator = PlattCalibrator.fit(cv["boosted_text"], y)  # fitted on whole-text out-of-fold scores, the kind the app produces
    group_means = {n: (float(train_x[n]["human"].mean()), float(train_x[n]["ai"].mean())) for n in FEATURE_NAMES}
    scorer = TextScorer(boosted, calibrator, tables, min_words, passage_words, group_means, prior_ai)

    # ---- step 6: the held-out texts, scored exactly as the web app scores a pasted text
    test = score_test_texts(scorer, texts, labels, kinds, test_idx)
    in_band = (test.passage_len >= band[0]) & (test.passage_len <= band[1])
    if len({int(v) for v in test.passage_y[in_band]}) < 2:
        raise ValueError(f"The test set has no passages of {band[0]}-{band[1]} words from both groups.")
    band_x, band_y = test.passage_x[in_band], test.passage_y[in_band]
    length_matched = evaluation_block(band_y, calibrator.probability(test.passage_raw[in_band]), n_boot, seed)
    length_matched["band"] = list(band)

    several_kinds = len(kind_names) > 1
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {"name": "unnamed", "is_demo": False, **(source or {})},
        "settings": settings,
        # The trees are a pickle, and a pickle can only be read back safely by the scikit-learn version that wrote it.
        "environment": {"scikit_learn": sklearn.__version__},
        "split": {
            "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
            "train_counts": {"human": int((y == 0).sum()), "ai": int((y == 1).sum())},
            "test_counts": {"human": int((test.y_text == 0).sum()), "ai": int((test.y_text == 1).sum())},
            "train_passages": int(len(px)),
            "test_passages": {"human": int((test.passage_y == 0).sum()), "ai": int((test.passage_y == 1).sum())},
            "by_source": {name: {"train": int((study_kinds == name).sum()), "test": int((test.kind_text == name).sum())} for name in kind_names},
        },
        "model": nb.to_dict(),  # the Naive Bayes baseline: kept for the comparison and for the Bayes-theorem walkthrough
        "boosted": {"n_features": len(FEATURE_NAMES), "max_depth": boost_depth, "max_iter": boost_iterations, "learning_rate": boost["learning_rate"],
                    "baseline": boosted.baseline.tolist(), "baseline_log_odds": boosted.baseline_log_odds, "prior_ai": prior_ai},
        "calibration": {
            **calibrator.to_dict(),
            "method": "Platt scaling on cross-validated whole-text scores",
            "test_before": calibration_scores(expit(test.raw_text), test.y_text),
            "test_after": calibration_scores(test.p_text, test.y_text),
            "reliability": reliability_bins(test.p_text, test.y_text),
        },
        "word_model": tables.frequency.to_dict(),
        "word_evidence": {**tables.evidence.to_dict(), "min_share": vocabulary_min_share, "kinds_of_writing": len(kind_names)},
        "descriptive": eda.describe_groups(train_x),
        "histograms": eda.histograms(train_x),
        "hypothesis_tests": eda.hypothesis_tests(train_x),
        "effects_by_source": eda.effects_by_kind(x, y, study_kinds, kind_names) if several_kinds else {},
        "single_feature_bayes": eda.single_feature_bayes(train_x, prior_ai),
        "distribution_fits": eda.distribution_fits(train_x),
        "model_comparison": model_comparison(nb, qda, x, y, cv, cv_folds, boost),
        "evaluation": {
            "text_level": evaluation_block(test.y_text, test.p_text, n_boot, seed),
            "length_matched": length_matched,
            # accuracy per kind of writing, so a weak spot cannot hide inside one overall number
            "by_source": {
                name: source_summary(test.y_text[test.kind_text == name], test.p_text[test.kind_text == name]) for name in kind_names
            } if several_kinds else {},
            # and the same texts scored by a model that never studied their kind of writing
            "unseen_source": (
                unseen_kind_evaluation(passages, y, study_kinds, texts, labels, kinds, test_idx, kind_names, boost, settings) if several_kinds else {}
            ),
        },
        "importance": permutation_importance(boosted, band_x, band_y, seed + 3),
        "length_confound": eda.length_confound(x, y, passage_wc, passages, study_kinds, kind_names),
        "independence_check": eda.independence_check(by_group),
        "reference_samples": eda.reference_samples(train_x, seed),
    }
    return artifact, boosted
