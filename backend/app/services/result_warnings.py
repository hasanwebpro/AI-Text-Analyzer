"""Warnings shown beside a result, each one a small rule.

SOLID: Open/Closed. To add a warning, write one function that returns a message (or None) and add it to ``RULES``.
The analyzer does not change.

STATS: outliers/extrapolation (values outside the training range), confounding (measurements that track length),
disagreement between passages, sample size (short texts).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.features.catalog import FEATURE_INFO
from app.inference.scoring import TextScore
from app.services.verdict import LIKELY_AI_ABOVE, LIKELY_HUMAN_BELOW, MIN_KNOWN_WORD_SHARE

SHORT_TEXT_WORDS = 50
CONFOUND_CORRELATION = 0.6
CONFOUND_MIN_EVIDENCE = 0.25  # log-odds: a length-tracking measurement that barely moved this score is not worth a warning
MIXED_TEXT_MIN_PASSAGES = 4
MIXED_TEXT_SHARE = 0.25  # at least a quarter of the passages on each side of the bands
_LABELS = {f["name"]: f["label"] for f in FEATURE_INFO}


@dataclass(frozen=True)
class ResultFacts:
    """Everything a warning rule may look at."""

    word_count: int
    score: TextScore
    passage_probabilities: np.ndarray
    known_word_share: float
    histograms: Mapping[str, Any]  # training distribution of each measurement
    length_correlations: Mapping[str, float]  # correlation of each measurement with passage length, in the study data


def not_english(facts: ResultFacts) -> str | None:
    """Warns when most words are unknown to the model (not English)."""
    if facts.known_word_share >= MIN_KNOWN_WORD_SHARE:
        return None
    return (f"Only {facts.known_word_share:.0%} of the words are ones the model knows. It learned from English text only, so this text "
            "(another language, a code listing or gibberish) cannot be judged and the score means nothing.")


def short_text(facts: ResultFacts) -> str | None:
    """Warns that very short texts give noisy scores."""
    if facts.word_count >= SHORT_TEXT_WORDS:
        return None
    return f"Only {facts.word_count} words. Averages over so few words are noisy, so treat the score loosely."


def mixed_text(facts: ResultFacts) -> str | None:
    """Warns when some passages read as AI and others as human."""
    p = facts.passage_probabilities
    if len(p) < MIXED_TEXT_MIN_PASSAGES:
        return None
    ai_share, human_share = float((p > LIKELY_AI_ABOVE).mean()), float((p < LIKELY_HUMAN_BELOW).mean())
    if ai_share < MIXED_TEXT_SHARE or human_share < MIXED_TEXT_SHARE:
        return None
    return (f"The passages disagree: {ai_share:.0%} read as AI and {human_share:.0%} as human. "
            "The text may mix both kinds of writing, so look at the passages rather than the single score.")


def outside_training_range(facts: ResultFacts) -> str | None:
    """STATS: warns when a value lies outside the training data (extrapolation)."""
    outside = [
        _LABELS[name].lower()
        for name, value in facts.score.mean_features.items()
        if not facts.histograms[name]["edges"][0] <= value <= facts.histograms[name]["edges"][-1]
    ]
    if not outside:
        return None
    return ("These values are outside the range seen in 98% of the training passages: " + ", ".join(outside)
            + ". The model is extrapolating.")


def length_confound(facts: ResultFacts) -> str | None:
    """STATS: warns when measurements that track length moved the score (confounding)."""
    moved = {c.feature: abs(c.evidence) for c in facts.score.contributions}
    confounded = {
        name: r
        for name, r in facts.length_correlations.items()
        if abs(r) >= CONFOUND_CORRELATION and moved.get(name, 0.0) >= CONFOUND_MIN_EVIDENCE
    }
    if not confounded:
        return None
    detail = ", ".join(f"{_LABELS[n].lower()} (r = {r:+.2f})" for n, r in confounded.items())
    return ("In the training data these measurements strongly track passage length, and they moved this score: " + detail
            + ". Part of the score may reflect length rather than style.")


# code -> rule, in the order the warnings are shown
RULES: tuple[tuple[str, Callable[[ResultFacts], str | None]], ...] = (
    ("not_english", not_english),
    ("short_text", short_text),
    ("mixed_text", mixed_text),
    ("outside_training_range", outside_training_range),
    ("length_confound", length_confound),
)


def warnings_for(facts: ResultFacts) -> list[dict[str, str]]:
    """Runs every rule in RULES and returns the warnings that apply."""
    return [{"code": code, "message": message} for code, rule in RULES if (message := rule(facts)) is not None]
