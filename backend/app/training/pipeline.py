"""The method as one reproducible function: ``train`` returns a JSON-ready artifact.

Order of work
    1. split the texts 80/20 (stratified by kind of writing and by human/AI), BEFORE anything is learned
    2. cut every study text into passages and measure them
    3. learn the two word tables from the study texts only; the word-evidence table is *cross-fitted*, so no passage is
       ever measured with a table that has seen its own label
    4. take one random passage from each study text (equal weight per text, independent samples) and describe, test,
       fit and compare models on those passages
    5. cross-validate, then calibrate the probabilities on the out-of-fold predictions
    6. score the held-out texts: as whole texts, as length-matched passages, per kind of writing, and once more with each
       kind of writing left out of the study set entirely

The artifact holds every statistic the web app shows, so a teacher can open the file and see which numbers the score
is built from. The boosted trees themselves are returned separately (they are saved next to the JSON).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy import stats as sp
from scipy.special import expit

from app.stats.bayes import bayes_posterior
from app.stats.boosted import BoostedModel
from app.stats.calibration import PlattCalibrator, brier_score, expected_calibration_error, log_loss, reliability_bins
from app.stats.descriptive import describe
from app.stats.distributions import best_fit, prepare_proportion
from app.stats.evaluation import auc, bootstrap_interval, evaluate, roc_curve
from app.stats.hypothesis import welch_t_test
from app.stats.multiple_testing import holm
from app.stats.multivariate import GaussianQDA
from app.stats.naive_bayes import GaussianNaiveBayes
from app.stats.passages import DEFAULT_PASSAGE_WORDS, split_into_passages
from app.stats.scoring import TextScorer
from app.stats.text_features import FEATURE_NAMES, STYLE_FEATURE_NAMES, TABLE_FEATURE_NAMES, TextTooShortError, style_features, tokenize_words
from app.stats.word_evidence import DEFAULT_MIN_SHARE, WordEvidence, common_vocabulary
from app.stats.word_model import WordModel
from app.stats.word_tables import WordTables

SCHEMA_VERSION = 4
# Depth 5 beat depth 3 by 2.8 points of accuracy (87.4% vs 84.6%) on nine kinds of writing without hurting the never-studied results; more trees did not help.
DEFAULT_BOOST_DEPTH = 5
HISTOGRAM_BINS = 24
REFERENCE_SAMPLE_SIZE = 500
IMPORTANCE_REPEATS = 3
_GROUPS = ("human", "ai")
_STYLE_COLUMNS = [FEATURE_NAMES.index(n) for n in STYLE_FEATURE_NAMES]
_TABLE_COLUMNS = [FEATURE_NAMES.index(n) for n in TABLE_FEATURE_NAMES]


def stratified_split(
    labels: np.ndarray, test_size: float, seed: int, strata: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Random split that keeps the proportions of every stratum (by default human/AI, or source x human/AI) the same in both parts."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")
    rng = np.random.default_rng(seed)
    groups = labels if strata is None else strata
    test_parts = []
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        rng.shuffle(idx)
        test_parts.append(idx[: int(round(len(idx) * test_size))])
    test_idx = np.sort(np.concatenate(test_parts))
    train_idx = np.setdiff1d(np.arange(len(labels)), test_idx)
    return train_idx, test_idx


def assign_folds(y: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """A fold number for every study text, with human and AI texts spread evenly over the folds."""
    rng = np.random.default_rng(seed + 1)
    fold_of = np.empty(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % folds
    return fold_of


# ---------------------------------------------------------------------------------------------- study sample
@dataclass(frozen=True)
class StudyPassages:
    """Every passage of every study text: its thirteen table-free measurements and its words.

    Keeping the words lets the two table-based measurements be recomputed cheaply for any word table (each
    cross-fitting fold, each "leave one kind of writing out" run) without measuring the text again.
    """

    style: list[np.ndarray]  # per text: (passages, 13)
    words: list[list[list[str]]]  # per text, per passage: its words
    lengths: list[np.ndarray]  # per text: words in each passage

    def text_words(self, i: int) -> list[str]:
        return [w for passage in self.words[i] for w in passage]


def read_passages(texts: Sequence[str], idx: np.ndarray, passage_words: int, min_words: int) -> StudyPassages:
    """Cut the texts ``idx`` into passages and measure each one. Raises TextTooShortError for a text under ``min_words`` words."""
    style, words, lengths = [], [], []
    for i in idx:
        rows, tokens = [], []
        for a, b in split_into_passages(texts[i], passage_words):
            piece = texts[i][a:b]
            piece_words = tokenize_words(piece)
            if len(piece_words) < max(min_words, 1):
                raise TextTooShortError(len(piece_words), min_words)
            measured = style_features(piece, piece_words)
            rows.append([measured[n] for n in STYLE_FEATURE_NAMES])
            tokens.append(piece_words)
        style.append(np.array(rows, dtype=float))
        words.append(tokens)
        lengths.append(np.array([len(t) for t in tokens], dtype=float))
    return StudyPassages(style, words, lengths)


def learn_tables(
    passages: StudyPassages, y: np.ndarray, kinds: np.ndarray, members: np.ndarray, fold_of: np.ndarray, folds: int, min_share: float
) -> tuple[WordTables, list[WordEvidence]]:
    """The word tables for the study texts ``members``: the final ones, plus one word-evidence table per fold.

    Fold f's table is counted WITHOUT the texts of fold f. Measuring a text with a table that counted its own words
    under its own label would let the label leak into the measurement (the model would look better than it is).
    ``fold_of`` holds the fold of each member, in the same order as ``members``.
    """
    words = [passages.text_words(i) for i in members]
    labels = y[members]
    by_kind: dict[str, list[list[str]]] = {}
    for tokens, kind in zip(words, kinds[members], strict=True):
        by_kind.setdefault(str(kind), []).append(tokens)
    vocabulary = common_vocabulary(by_kind, min_share)
    if not vocabulary:
        raise ValueError("No word is common to every kind of writing; the corpus is too small or too uneven.")

    def table(keep: np.ndarray) -> WordEvidence:
        human = (w for w, label, k in zip(words, labels, keep, strict=True) if k and label == 0)
        ai = (w for w, label, k in zip(words, labels, keep, strict=True) if k and label == 1)
        return WordEvidence.fit(human, ai, vocabulary)

    everything = np.ones(len(members), dtype=bool)
    tables = WordTables(WordModel.fit(words), table(everything))
    return tables, [table(fold_of != f) for f in range(folds)]


def measure(passages: StudyPassages, i: int, frequency: WordModel, evidence: WordEvidence) -> np.ndarray:
    """All fifteen measurements for every passage of study text ``i``, with the given word tables."""
    out = np.empty((len(passages.style[i]), len(FEATURE_NAMES)))
    out[:, _STYLE_COLUMNS] = passages.style[i]
    out[:, _TABLE_COLUMNS] = [[frequency.surprisal(words), evidence.evidence(words)] for words in passages.words[i]]
    return out


def one_passage_per_text(matrices: list[np.ndarray], lengths: list[np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One random passage per study text: every text counts once, and the rows are independent of each other."""
    picks = [int(rng.integers(len(m))) for m in matrices]
    x = np.array([m[k] for m, k in zip(matrices, picks, strict=True)])
    wc = np.array([ln[k] for ln, k in zip(lengths, picks, strict=True)])
    return x, wc


# ---------------------------------------------------------------------------------------------- description
def _describe_with_whiskers(values: np.ndarray) -> dict[str, float]:
    """Descriptive stats plus Tukey whiskers (furthest points within 1.5 x IQR) for the box plot."""
    d = describe(values).to_dict()
    iqr = d["q3"] - d["q1"]
    inside = values[(values >= d["q1"] - 1.5 * iqr) & (values <= d["q3"] + 1.5 * iqr)]
    d["whisker_low"], d["whisker_high"] = float(inside.min()), float(inside.max())
    return d


def _histograms(train_x: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    out = {}
    for name in FEATURE_NAMES:
        pooled = np.concatenate([train_x[name]["human"], train_x[name]["ai"]])
        low, high = np.percentile(pooled, [1, 99])
        if high <= low:
            high = low + 1.0
        edges = np.linspace(low, high, HISTOGRAM_BINS + 1)
        entry: dict[str, Any] = {"edges": edges.tolist()}
        for group in _GROUPS:
            density, _ = np.histogram(train_x[name][group], bins=edges, density=True)
            entry[group] = np.nan_to_num(density).tolist()
        out[name] = entry
    return out


def _hypothesis_tests(train_x: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Welch t-test per feature (group 1 = human, so a positive gap means humans score higher), plus Holm-adjusted
    p-values for running many tests at once and a rank-based Mann-Whitney check that does not assume normality."""
    results = {n: welch_t_test(train_x[n]["human"], train_x[n]["ai"]).to_dict() for n in FEATURE_NAMES}
    adjusted = holm([results[n]["p_value"] for n in FEATURE_NAMES])
    for name, p_holm in zip(FEATURE_NAMES, adjusted, strict=True):
        results[name]["p_holm"] = p_holm
        results[name]["significant_holm"] = p_holm < results[name]["alpha"]
        both = np.concatenate([train_x[name]["human"], train_x[name]["ai"]])
        results[name]["mann_whitney_p"] = 1.0 if np.ptp(both) == 0 else float(sp.mannwhitneyu(train_x[name]["human"], train_x[name]["ai"]).pvalue)
    return results


def _effects_by_kind(x: np.ndarray, y: np.ndarray, kinds: np.ndarray, kind_names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Cohen's d (human minus AI) of every measurement, separately within each kind of writing.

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


def _single_feature_bayes(train_x: dict[str, dict[str, np.ndarray]], prior_ai: float) -> dict[str, Any]:
    """The proposal's illustration on real data: F = 'feature is above the cut-off' (midpoint of the group means).

    The posterior is computed twice, with Bayes' theorem and by counting, to show the two routes agree.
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


def _distribution_fits(train_x: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    return {name: {g: best_fit(prepare_proportion(train_x[name][g])) for g in _GROUPS} for name in FEATURE_NAMES}


def _safe_corr(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(matrix, rowvar=False), nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0  # a measurement that never varies is correlated with nothing
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------------------------- models
def passage_training_set(
    matrices: list[np.ndarray], y: np.ndarray, texts: np.ndarray, kinds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All passages of the given study texts, with their text's label and a weight for each passage.

    The weights do two things. Inside a text, its passages share one unit of weight, so a long text counts no more than a
    short one. Across the corpus, every cell (kind of writing x human/AI) gets the same total weight, so the largest
    dataset cannot dominate what is learned and a small group is not ignored (post-stratification weights).
    """
    x = np.vstack([matrices[i] for i in texts])
    counts = np.array([len(matrices[i]) for i in texts])
    labels = np.repeat(y[texts], counts)
    weights = np.repeat(1.0 / counts, counts)
    cells = np.repeat([f"{kind}|{label}" for kind, label in zip(kinds[texts], y[texts], strict=True)], counts)
    for cell in np.unique(cells):
        weights[cells == cell] /= weights[cells == cell].sum()
    return x, labels, weights * len(weights) / weights.sum()  # rescaled to average 1, the scale the tree learner expects


def _mean_by_text(scores: np.ndarray, matrices: list[np.ndarray], texts: np.ndarray) -> np.ndarray:
    """Average each text's passage scores (how the app scores a pasted text)."""
    counts = np.array([len(matrices[i]) for i in texts])
    return np.add.reduceat(scores, np.r_[0, np.cumsum(counts)[:-1]]) / counts


def cross_validated_log_odds(
    x: np.ndarray, y: np.ndarray, matrices: list[np.ndarray], kinds: np.ndarray, fold_of: np.ndarray, seed: int, boost: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Out-of-fold scores: each text is scored by models that never saw it.

    Returns, per study text, ``nb_text``, ``qda_text`` and ``boosted_text``: the mean score over the text's passages
    (how the app scores a pasted text).
    """
    out = {k: np.zeros(len(y)) for k in ("nb_text", "qda_text", "boosted_text")}
    for f in np.unique(fold_of):
        fit, held = fold_of != f, fold_of == f
        nb = GaussianNaiveBayes.fit(FEATURE_NAMES, x[fit & (y == 0)], x[fit & (y == 1)])
        qda = GaussianQDA.fit(FEATURE_NAMES, x[fit & (y == 0)], x[fit & (y == 1)])
        held_texts = np.flatnonzero(held)
        held_x = np.vstack([matrices[i] for i in held_texts])
        out["nb_text"][held_texts] = _mean_by_text(nb.log_odds(held_x), matrices, held_texts)
        out["qda_text"][held_texts] = _mean_by_text(qda.log_odds(held_x), matrices, held_texts)
        px, py, pw = passage_training_set(matrices, y, np.flatnonzero(fit), kinds)
        model = BoostedModel.fit(FEATURE_NAMES, px, py, pw, seed=seed + int(f), **boost)
        out["boosted_text"][held_texts] = _mean_by_text(model.log_odds(held_x), matrices, held_texts)
    return out


def _score_metrics(log_odds: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = expit(log_odds)
    return {"accuracy": float(((log_odds >= 0).astype(int) == y).mean()), "auc": auc(y, log_odds),
            "log_loss": log_loss(p, y), "brier": brier_score(p, y)}


def _model_comparison(
    nb: GaussianNaiveBayes, qda: GaussianQDA, x: np.ndarray, y: np.ndarray, cv: Mapping[str, np.ndarray], folds: int, boost: Mapping[str, Any]
) -> dict[str, Any]:
    """Naive Bayes (the proposal's model), a full-covariance Gaussian, and the boosted trees we score with, all scored by
    cross-validation on whole texts. AIC and BIC exist only for the two likelihood-based models."""
    n = len(y)
    out: dict[str, Any] = {"cv_folds": folds, "level": "whole texts"}
    for name, model, oof in (("naive_bayes", nb, cv["nb_text"]), ("qda", qda, cv["qda_text"])):
        ll = model.joint_log_likelihood(x, y)
        k = model.n_parameters
        m = _score_metrics(oof, y)
        out[name] = {"n_parameters": k, "log_likelihood": ll, "aic": 2 * k - 2 * ll, "bic": k * float(np.log(n)) - 2 * ll,
                     "cv_accuracy": m["accuracy"], "cv_auc": m["auc"], "cv_log_loss": m["log_loss"], "cv_brier": m["brier"]}
    m = _score_metrics(cv["boosted_text"], y)
    out["boosted"] = {"n_trees": boost["max_iter"], "max_depth": boost["max_depth"],
                      "cv_accuracy": m["accuracy"], "cv_auc": m["auc"], "cv_log_loss": m["log_loss"], "cv_brier": m["brier"]}
    return out


# ---------------------------------------------------------------------------------------------- evaluation
def _evaluation_block(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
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


def _source_summary(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Held-out results for one kind of writing (None for the AUC if only one class is present)."""
    e = evaluate(y.tolist(), (p >= 0.5).astype(int).tolist())
    specificity = e.true_negative / max(e.true_negative + e.false_positive, 1)
    both = 0 < int(y.sum()) < len(y)
    return {
        "n": int(len(y)), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
        "accuracy": e.accuracy, "recall": e.recall, "specificity": specificity,
        "balanced_accuracy": (e.recall + specificity) / 2, "auc": auc(y, p) if both else None,
    }


def _calibration_scores(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {"log_loss": log_loss(p, y), "brier": brier_score(p, y), "ece": expected_calibration_error(p, y)}


def _permutation_importance(model: BoostedModel, x: np.ndarray, y: np.ndarray, seed: int) -> dict[str, Any]:
    """How much does the model rely on each measurement? Scramble that column among the test passages (which breaks its
    link with the label but keeps its distribution) and see how far the AUC falls."""
    rng = np.random.default_rng(seed)
    baseline = _score_metrics(model.log_odds(x), y)
    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        scrambled = []
        for _ in range(IMPORTANCE_REPEATS):
            xs = x.copy()
            xs[:, j] = rng.permutation(xs[:, j])
            scrambled.append(_score_metrics(model.log_odds(xs), y))
        accuracy, area = float(np.mean([m["accuracy"] for m in scrambled])), float(np.mean([m["auc"] for m in scrambled]))
        rows.append({"feature": name, "accuracy": accuracy, "auc": area, "auc_drop": baseline["auc"] - area})
    return {"method": "permutation", "repeats": IMPORTANCE_REPEATS, "baseline": baseline, "rows": rows}


def _unseen_kind_evaluation(
    passages: StudyPassages, y: np.ndarray, study_kinds: np.ndarray, texts: Sequence[str], labels: np.ndarray, kinds: np.ndarray,
    test_idx: np.ndarray, kind_names: Sequence[str], boost: Mapping[str, Any], settings: Mapping[str, Any],
) -> dict[str, Any]:
    """The hardest honest test: for each kind of writing, learn everything (word tables and model) from the OTHER kinds
    only, then score that kind's held-out texts. It answers "how well would this work on writing unlike anything in the
    study set?", which is the situation of any text a user pastes."""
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
        out[name] = {**_source_summary(labels[held], expit(raw)), "study_texts": int(len(members))}
    return out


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
    texts, labels = df["text"].tolist(), df["label"].to_numpy()
    kinds = np.array(df["source"].tolist() if "source" in df.columns else ["all"] * len(df))
    kind_names = sorted(set(kinds.tolist()))
    strata = np.array([kind_names.index(s) for s in kinds]) * 2 + labels
    train_idx, test_idx = stratified_split(labels, test_size, seed, strata=strata)
    y, study_kinds = labels[train_idx], kinds[train_idx]

    # ---- measure the study texts; the word-evidence measurement of each text comes from a table that never counted it
    passages = read_passages(texts, train_idx, passage_words, min_words)
    everyone = np.arange(len(train_idx))
    fold_of = assign_folds(y, cv_folds, seed)
    tables, evidence_by_fold = learn_tables(passages, y, study_kinds, everyone, fold_of, cv_folds, vocabulary_min_share)
    matrices = [measure(passages, i, tables.frequency, evidence_by_fold[fold_of[i]]) for i in everyone]

    x, passage_wc = one_passage_per_text(matrices, passages.lengths, np.random.default_rng(seed))
    by_group = {"human": x[y == 0], "ai": x[y == 1]}
    train_x = {n: {g: by_group[g][:, j] for g in _GROUPS} for j, n in enumerate(FEATURE_NAMES)}
    prior_ai = float((y == 1).mean())

    nb = GaussianNaiveBayes.fit(FEATURE_NAMES, by_group["human"], by_group["ai"])
    qda = GaussianQDA.fit(FEATURE_NAMES, by_group["human"], by_group["ai"])
    boost = {"max_depth": boost_depth, "max_iter": boost_iterations, "learning_rate": 0.1}
    cv = cross_validated_log_odds(x, y, matrices, study_kinds, fold_of, seed, boost)
    px, py, pw = passage_training_set(matrices, y, everyone, study_kinds)  # every passage, weighted so each kind x group counts equally
    boosted = BoostedModel.fit(FEATURE_NAMES, px, py, pw, seed=seed, **boost)
    calibrator = PlattCalibrator.fit(cv["boosted_text"], y)  # fitted on whole-text out-of-fold scores, the kind the app produces
    group_means = {n: (float(train_x[n]["human"].mean()), float(train_x[n]["ai"].mean())) for n in FEATURE_NAMES}
    scorer = TextScorer(boosted, calibrator, tables, min_words, passage_words, group_means, prior_ai)

    # ---- the held-out texts, scored exactly as the web app scores a pasted text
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
    y_text, raw_text, p_text, kind_text = np.array(y_text), np.array(raw_text), np.array(p_text), np.array(kind_text)
    passage_x, passage_y = np.array(passage_x), np.array(passage_y)
    passage_len, passage_raw = np.array(passage_len), np.array(passage_raw)

    in_band = (passage_len >= band[0]) & (passage_len <= band[1])
    if len({int(v) for v in passage_y[in_band]}) < 2:
        raise ValueError(f"The test set has no passages of {band[0]}-{band[1]} words from both groups.")
    band_x, band_y = passage_x[in_band], passage_y[in_band]
    length_matched = _evaluation_block(band_y, calibrator.probability(passage_raw[in_band]), n_boot, seed)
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
            "test_counts": {"human": int((y_text == 0).sum()), "ai": int((y_text == 1).sum())},
            "train_passages": int(len(px)),
            "test_passages": {"human": int((passage_y == 0).sum()), "ai": int((passage_y == 1).sum())},
            "by_source": {name: {"train": int((study_kinds == name).sum()), "test": int((kind_text == name).sum())} for name in kind_names},
        },
        "model": nb.to_dict(),  # the Naive Bayes baseline: kept for the comparison and for the Bayes-theorem walkthrough
        "boosted": {"n_features": len(FEATURE_NAMES), "max_depth": boost_depth, "max_iter": boost_iterations, "learning_rate": boost["learning_rate"],
                    "baseline": boosted.baseline.tolist(), "baseline_log_odds": boosted.baseline_log_odds, "prior_ai": prior_ai},
        "calibration": {
            **calibrator.to_dict(),
            "method": "Platt scaling on cross-validated whole-text scores",
            "test_before": _calibration_scores(expit(raw_text), y_text),
            "test_after": _calibration_scores(p_text, y_text),
            "reliability": reliability_bins(p_text, y_text),
        },
        "word_model": tables.frequency.to_dict(),
        "word_evidence": {**tables.evidence.to_dict(), "min_share": vocabulary_min_share, "kinds_of_writing": len(kind_names)},
        "descriptive": {n: {g: _describe_with_whiskers(train_x[n][g]) for g in _GROUPS} for n in FEATURE_NAMES},
        "histograms": _histograms(train_x),
        "hypothesis_tests": _hypothesis_tests(train_x),
        "effects_by_source": _effects_by_kind(x, y, study_kinds, kind_names) if several_kinds else {},
        "single_feature_bayes": _single_feature_bayes(train_x, prior_ai),
        "distribution_fits": _distribution_fits(train_x),
        "model_comparison": _model_comparison(nb, qda, x, y, cv, cv_folds, boost),
        "evaluation": {
            "text_level": _evaluation_block(y_text, p_text, n_boot, seed),
            "length_matched": length_matched,
            # accuracy per kind of writing, so a weak spot cannot hide inside one overall number
            "by_source": {name: _source_summary(y_text[kind_text == name], p_text[kind_text == name]) for name in kind_names} if several_kinds else {},
            # and the same texts scored by a model that never studied their kind of writing
            "unseen_source": (
                _unseen_kind_evaluation(passages, y, study_kinds, texts, labels, kinds, test_idx, kind_names, boost, settings) if several_kinds else {}
            ),
        },
        "importance": _permutation_importance(boosted, band_x, band_y, seed + 3),
        "length_confound": {
            "passage_word_count": {g: describe(passage_wc[y == k]).to_dict() for k, g in enumerate(_GROUPS)},
            "text_word_count": {
                g: describe(np.array([len(passages.text_words(i)) for i in everyone if y[i] == k], dtype=float)).to_dict()
                for k, g in enumerate(_GROUPS)
            },
            # the length gap lives inside some kinds of writing (abstracts), so it is reported for each kind
            "text_word_count_by_source": {
                kind: {
                    g: describe(np.array([len(passages.text_words(i)) for i in everyone if y[i] == k and study_kinds[i] == kind], dtype=float)).to_dict()
                    for k, g in enumerate(_GROUPS)
                }
                for kind in kind_names
            } if several_kinds else {},
            "correlation_with_word_count": {n: _correlation(x[:, j], passage_wc) for j, n in enumerate(FEATURE_NAMES)},
        },
        "independence_check": {
            "feature_names": list(FEATURE_NAMES),
            "human": _safe_corr(by_group["human"]).tolist(),
            "ai": _safe_corr(by_group["ai"]).tolist(),
        },
        "reference_samples": {
            n: {
                g: np.round(
                    np.random.default_rng(seed + 2).choice(train_x[n][g], size=min(REFERENCE_SAMPLE_SIZE, len(train_x[n][g])), replace=False), 4
                ).tolist()
                for g in _GROUPS
            }
            for n in FEATURE_NAMES
        },
    }
    return artifact, boosted
