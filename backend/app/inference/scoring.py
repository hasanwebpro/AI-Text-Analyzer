"""Score one whole text: cut it into passages, score each with the boosted model, average, calibrate, add an interval.

ML STEP: inference, using the trained model on a new text.

    text -> passages -> 18 features each -> model log-odds -> mean over passages -> Platt calibration -> probability

STATS: averaging log-odds across passages (instead of adding them) means a long text is not automatically more extreme
than a short one. A 95% t-interval over the passages shows how much they disagree. Every passage is explained with
Shapley values, and the text's explanation is the average over its passages, so

    baseline + sum of the evidence = the score        holds exactly, for each passage and for the whole text.

SOLID: Dependency Inversion. The scorer needs "a model that gives log-odds and explanations" (ExplainableModel), not
a particular class, and receives the model, calibrator and word tables from outside.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats as sp
from scipy.special import expit

from app.classifiers.base import ExplainableModel
from app.evaluation.calibration import PlattCalibrator
from app.features.passages import split_into_passages
from app.features.text_features import FEATURE_NAMES, extract_features, tokenize_words
from app.features.word_tables import WordTables

MIN_PASSAGES_FOR_INTERVAL = 3
INTERVAL_LEVEL = 0.95
NEUTRAL_EVIDENCE = 0.05
MAX_SHAPLEY_ORDERS = 32  # each is also tried reversed: 64 feature orders per passage
MIN_SHAPLEY_ORDERS = 8
SHAPLEY_BUDGET = 32 * 40  # orders x passages: up to 40 passages get the full number of orders


@dataclass(frozen=True)
class PassageScore:
    """One passage: where it is in the text, its measurements and its score."""
    start: int
    end: int
    word_count: int
    features: dict[str, float]
    raw_log_odds: float
    evidence: dict[str, float] | None  # Shapley evidence per measurement; None when the explanation was not asked for


@dataclass(frozen=True)
class FeatureContribution:
    """One measurement's average value and its share of the text's score."""
    feature: str
    value: float  # average over the passages
    evidence: float  # average Shapley evidence: log-odds toward AI (positive) or human (negative)
    direction: str  # "ai", "human" or "neutral"
    human_mean: float  # what human and AI passages look like on this measurement, for the chart
    ai_mean: float


@dataclass(frozen=True)
class TextScore:
    """The result for a whole text, with everything needed to explain it."""
    passages: tuple[PassageScore, ...]
    baseline_log_odds: float  # the score of a typical text: where the evidence starts
    prior_ai: float  # share of AI texts in the training data
    mean_features: dict[str, float]
    mean_evidence: dict[str, float]
    contributions: tuple[FeatureContribution, ...]
    raw_log_odds: float
    calibrated_log_odds: float
    probability_ai: float
    raw_probability_ai: float
    interval: tuple[float, float] | None  # 95% interval for the probability; needs 3 or more passages
    timings_ms: dict[str, float]  # real time spent in each stage, for the progress screen


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def shapley_orders(n_passages: int) -> int:
    """Feature orders sampled per passage. Long documents use fewer per passage, so the total work stays bounded.

    The shares add up exactly to the score whatever the number of orders; fewer orders only make one passage's split a
    little noisier, and the text's explanation averages that noise over many passages.
    """
    return max(MIN_SHAPLEY_ORDERS, min(MAX_SHAPLEY_ORDERS, SHAPLEY_BUDGET // max(n_passages, 1)))


def evidence_direction(evidence: float) -> str:
    """Which way a share of the score points; very small ones count as neutral."""
    if abs(evidence) < NEUTRAL_EVIDENCE:
        return "neutral"
    return "ai" if evidence > 0 else "human"


class TextScorer:
    """Scores a text: cut into passages, measure, score each one, average, calibrate.

    SOLID (Dependency Inversion): accepts any explainable model, not one particular class.
    """
    def __init__(
        self,
        model: ExplainableModel,
        calibrator: PlattCalibrator,
        tables: WordTables,
        min_words: int,
        passage_words: int,
        group_means: Mapping[str, tuple[float, float]],
        train_prior: float,
    ) -> None:
        self.model, self.calibrator, self.tables = model, calibrator, tables
        self.min_words, self.passage_words = min_words, passage_words
        self.group_means, self.train_prior = dict(group_means), train_prior

    def score(self, text: str, prior_ai: float | None = None, explain: bool = True) -> TextScore:
        """Raises TextTooShortError when the text has fewer than ``min_words`` words.

        ``prior_ai`` asks "what if only this share of texts were AI?": the score moves by the change in base-rate log-odds.
        """
        clock = time.perf_counter
        t0 = clock()
        spans = split_into_passages(text, self.passage_words)
        t1 = clock()
        pieces = [text[a:b] for a, b in spans]
        features = [extract_features(piece, self.tables, self.min_words) for piece in pieces]
        matrix = np.array([[f[n] for n in FEATURE_NAMES] for f in features])
        t2 = clock()

        shift = 0.0 if prior_ai is None else _logit(prior_ai) - _logit(self.train_prior)
        passage_raw = self.model.log_odds(matrix) + shift
        raw = float(passage_raw.mean())

        contributions: tuple[FeatureContribution, ...] = ()
        mean_evidence: dict[str, float] = {}
        passage_evidence: list[dict[str, float] | None] = [None] * len(matrix)
        if explain:
            phi = self.model.explain_many(matrix, n_permutations=shapley_orders(len(matrix)), seed=0)
            passage_evidence = [{n: float(row[j]) for j, n in enumerate(FEATURE_NAMES)} for row in phi]
            mean_evidence = {n: float(phi[:, j].mean()) for j, n in enumerate(FEATURE_NAMES)}
            contributions = tuple(
                FeatureContribution(
                    feature=n,
                    value=float(matrix[:, j].mean()),
                    evidence=mean_evidence[n],
                    direction=evidence_direction(mean_evidence[n]),
                    human_mean=self.group_means[n][0],
                    ai_mean=self.group_means[n][1],
                )
                for j, n in enumerate(FEATURE_NAMES)
            )
        t3 = clock()

        calibrated = float(self.calibrator.apply(np.array([raw]))[0])
        passages = tuple(
            PassageScore(a, b, len(tokenize_words(piece)), f, float(r), e)
            for (a, b), piece, f, r, e in zip(spans, pieces, features, passage_raw, passage_evidence, strict=True)
        )
        return TextScore(
            passages=passages,
            baseline_log_odds=self.model.baseline_log_odds + shift,
            prior_ai=self.train_prior if prior_ai is None else prior_ai,
            mean_features={n: float(matrix[:, j].mean()) for j, n in enumerate(FEATURE_NAMES)},
            mean_evidence=mean_evidence,
            contributions=contributions,
            raw_log_odds=raw,
            calibrated_log_odds=calibrated,
            probability_ai=float(expit(calibrated)),
            raw_probability_ai=float(expit(raw)),
            interval=self._interval(passage_raw.tolist()),
            timings_ms={"passages": (t1 - t0) * 1000, "features": (t2 - t1) * 1000, "evidence": (t3 - t2) * 1000},
        )

    def _interval(self, passage_log_odds: list[float]) -> tuple[float, float] | None:
        n = len(passage_log_odds)
        if n < MIN_PASSAGES_FOR_INTERVAL:
            return None
        mean, sd = float(np.mean(passage_log_odds)), float(np.std(passage_log_odds, ddof=1))
        margin = float(sp.t.ppf(1 - (1 - INTERVAL_LEVEL) / 2, n - 1)) * sd / math.sqrt(n)
        ends = self.calibrator.apply(np.array([mean - margin, mean + margin]))
        return float(expit(ends[0])), float(expit(ends[1]))
