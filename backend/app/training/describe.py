"""ML STEP: exploratory data analysis. Describe and test the study data before any model is fitted.

Every function takes the one-passage-per-text sample (independent observations) and returns plain JSON-ready data,
which becomes one section of model.json and one chapter of the app's "How it works".

STATS used here: descriptive statistics, histograms, Welch's t-test, Cohen's d, Holm correction, Mann-Whitney test,
conditional probability / Bayes' theorem, distribution fitting (normal, log-normal, gamma, beta), correlation.

SOLID: Single Responsibility. This module describes; it does not split, fit classifiers or score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats as sp

from app.analysis.bayes import bayes_posterior
from app.analysis.descriptive import describe
from app.analysis.distributions import best_fit, prepare_proportion
from app.analysis.hypothesis import welch_t_test
from app.analysis.multiple_testing import holm
from app.features.text_features import FEATURE_NAMES
from app.training.study_set import StudyPassages

HISTOGRAM_BINS = 24
REFERENCE_SAMPLE_SIZE = 500
GROUPS = ("human", "ai")  # label 0 = human, label 1 = AI


def _describe_with_whiskers(values: np.ndarray) -> dict[str, float]:
    """Descriptive stats plus Tukey whiskers (furthest points within 1.5 x IQR) for the box plot."""
    d = describe(values).to_dict()
    iqr = d["q3"] - d["q1"]
    inside = values[(values >= d["q1"] - 1.5 * iqr) & (values <= d["q3"] + 1.5 * iqr)]
    d["whisker_low"], d["whisker_high"] = float(inside.min()), float(inside.max())
    return d


def describe_groups(train_x: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """STATS: mean, median, SD, quartiles and skewness of every measurement, for human and AI passages."""
    return {n: {g: _describe_with_whiskers(train_x[n][g]) for g in GROUPS} for n in FEATURE_NAMES}


def histograms(train_x: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """Probability-density histograms on shared bin edges (1st to 99th percentile), one pair per measurement."""
    out = {}
    for name in FEATURE_NAMES:
        pooled = np.concatenate([train_x[name]["human"], train_x[name]["ai"]])
        low, high = np.percentile(pooled, [1, 99])
        if high <= low:
            high = low + 1.0
        edges = np.linspace(low, high, HISTOGRAM_BINS + 1)
        entry: dict[str, Any] = {"edges": edges.tolist()}
        for group in GROUPS:
            density, _ = np.histogram(train_x[name][group], bins=edges, density=True)
            entry[group] = np.nan_to_num(density).tolist()
        out[name] = entry
    return out


def hypothesis_tests(train_x: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """STATS: Welch t-test per measurement (group 1 = human, so a positive gap means humans score higher), plus
    Holm-adjusted p-values for running many tests at once, and a rank-based Mann-Whitney check without normality."""
    results = {n: welch_t_test(train_x[n]["human"], train_x[n]["ai"]).to_dict() for n in FEATURE_NAMES}
    adjusted = holm([results[n]["p_value"] for n in FEATURE_NAMES])
    for name, p_holm in zip(FEATURE_NAMES, adjusted, strict=True):
        results[name]["p_holm"] = p_holm
        results[name]["significant_holm"] = p_holm < results[name]["alpha"]
        both = np.concatenate([train_x[name]["human"], train_x[name]["ai"]])
        results[name]["mann_whitney_p"] = 1.0 if np.ptp(both) == 0 else float(sp.mannwhitneyu(train_x[name]["human"], train_x[name]["ai"]).pvalue)
    return results


def effects_by_kind(x: np.ndarray, y: np.ndarray, kinds: np.ndarray, kind_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """STATS: Cohen's d (human minus AI) of every measurement, separately within each kind of writing.

    A measurement whose sign changes from one kind to another means opposite things in different kinds of writing. One
    bell curve per group cannot express that, which is the reason the scoring model has to allow interactions.
    """
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(FEATURE_NAMES):
        out[name] = {}
        for kind in kind_names:
            human, ai = x[(kinds == kind) & (y == 0), j], x[(kinds == kind) & (y == 1), j]
            if len(human) >= 2 and len(ai) >= 2:
                out[name][kind] = welch_t_test(human, ai).cohens_d
    return out


def single_feature_bayes(train_x: Mapping[str, Mapping[str, np.ndarray]], prior_ai: float) -> dict[str, Any]:
    """STATS: Bayes' theorem on real data, with F = 'measurement is above the cut-off' (midpoint of the group means).

    The posterior P(AI | F) is computed twice, with Bayes' theorem and by direct counting, to show the two routes agree.
    """
    out = {}
    for name in FEATURE_NAMES:
        human, ai = train_x[name]["human"], train_x[name]["ai"]
        cutoff = float((human.mean() + ai.mean()) / 2)
        ai_above, human_above = int((ai > cutoff).sum()), int((human > cutoff).sum())
        if ai_above + human_above == 0:
            out[name] = {"cutoff": cutoff, "posterior": None, "direct_posterior": None}
            continue
        result = bayes_posterior(float((ai > cutoff).mean()), float((human > cutoff).mean()), prior_ai)
        out[name] = {
            "cutoff": cutoff,
            "p_f_given_a": result.p_f_given_a,
            "p_f_given_not_a": result.p_f_given_not_a,
            "prior_a": prior_ai,
            "p_f": result.p_f,
            "posterior": result.posterior,
            "direct_posterior": ai_above / (ai_above + human_above),
        }
    return out


def distribution_fits(train_x: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """STATS: which probability distribution describes each measurement best (compared by AIC)."""
    return {name: {g: best_fit(prepare_proportion(train_x[name][g])) for g in GROUPS} for name in FEATURE_NAMES}


def _safe_corr(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(matrix, rowvar=False), nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def independence_check(by_group: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """STATS: correlation matrices. Strong off-diagonal values show the independence assumption of Naive Bayes is false."""
    return {
        "feature_names": list(FEATURE_NAMES),
        "human": _safe_corr(by_group["human"]).tolist(),
        "ai": _safe_corr(by_group["ai"]).tolist(),
    }


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0  # a measurement that never varies is correlated with nothing
    return float(np.corrcoef(a, b)[0, 1])


def length_confound(
    x: np.ndarray,
    y: np.ndarray,
    passage_wc: np.ndarray,
    passages: StudyPassages,
    study_kinds: np.ndarray,
    kind_names: Sequence[str],
) -> dict[str, Any]:
    """STATS: confounding check. Do human and AI texts differ in length, and does any measurement just track length?

    The first version of this project reached 98% accuracy mostly because human abstracts are six times longer than AI
    ones. These numbers keep that shortcut visible.
    """
    everyone = range(len(y))

    def words_per_text(mask) -> np.ndarray:
        """Word counts of the chosen texts."""
        return np.array([len(passages.text_words(i)) for i in everyone if mask(i)], dtype=float)

    return {
        "passage_word_count": {g: describe(passage_wc[y == k]).to_dict() for k, g in enumerate(GROUPS)},
        "text_word_count": {g: describe(words_per_text(lambda i, k=k: y[i] == k)).to_dict() for k, g in enumerate(GROUPS)},
        # the length gap lives inside some kinds of writing (abstracts), so it is reported for each kind
        "text_word_count_by_source": {
            kind: {
                g: describe(words_per_text(lambda i, k=k, kind=kind: y[i] == k and study_kinds[i] == kind)).to_dict()
                for k, g in enumerate(GROUPS)
            }
            for kind in kind_names
        } if len(kind_names) > 1 else {},
        "correlation_with_word_count": {n: _correlation(x[:, j], passage_wc) for j, n in enumerate(FEATURE_NAMES)},
    }


def reference_samples(train_x: Mapping[str, Mapping[str, np.ndarray]], seed: int) -> dict[str, Any]:
    """A few hundred real values per measurement and group, for the central-limit-theorem lab in the app."""
    return {
        n: {
            g: np.round(
                np.random.default_rng(seed + 2).choice(train_x[n][g], size=min(REFERENCE_SAMPLE_SIZE, len(train_x[n][g])), replace=False), 4
            ).tolist()
            for g in GROUPS
        }
        for n in FEATURE_NAMES
    }
