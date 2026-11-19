"""Use case: score one text and explain the score. All statistics live in app.stats; this only orchestrates."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from typing import Any

import numpy as np
from scipy.special import expit

from app.services.model_store import ModelStore
from app.stats.feature_info import FEATURE_FAMILIES, FEATURE_INFO
from app.stats.scoring import FeatureContribution, TextScore
from app.stats.text_features import count_sentences, tokenize_words

# Verdict bands. The middle band exists on purpose: a score near 50% is "we cannot tell", not a verdict.
LIKELY_HUMAN_BELOW = 0.35
LIKELY_AI_ABOVE = 0.65
SHORT_TEXT_WORDS = 50
CONFOUND_CORRELATION = 0.6
CONFOUND_MIN_EVIDENCE = 0.25  # log-odds: a length-tracking measurement that barely moved this score is not worth a warning
PRIOR_SENSITIVITY = (0.1, 0.5, 0.9)
MIN_KNOWN_WORD_SHARE = 0.6  # English text knows 0.82 to 1.0 of its words in the model's vocabulary; other languages and gibberish 0.0 to 0.36
MIXED_TEXT_MIN_PASSAGES = 4
MIXED_TEXT_SHARE = 0.25  # at least a quarter of the passages on each side of the bands
STRONGEST_WORDS = 10
MIN_WORD_EVIDENCE = 0.1  # a word used about equally by both groups (under 10% apart) is not worth naming
_ROUND = 4  # decimals kept for per-passage numbers, to keep long documents' responses small

DISCLAIMER = (
    "This score is a statistical estimate, not proof. It must never be used on its own to accuse anyone "
    "of using AI."
)
_VERDICT_LABELS = {"likely_human": "Likely human-written", "uncertain": "Can't tell", "likely_ai": "Likely AI-generated"}
_INFO = {f["name"]: f for f in FEATURE_INFO}


class TextTooLongError(ValueError):
    def __init__(self, length: int, max_chars: int) -> None:
        super().__init__(f"Text has {length} characters; the limit is {max_chars}.")
        self.length, self.max_chars = length, max_chars


def verdict_for(probability_ai: float) -> str:
    if probability_ai < LIKELY_HUMAN_BELOW:
        return "likely_human"
    if probability_ai > LIKELY_AI_ABOVE:
        return "likely_ai"
    return "uncertain"


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _odds_phrase(evidence: float) -> str:
    factor = math.exp(abs(evidence))
    return f"{factor:.1f}x" if factor < 100 else "more than 100x"


def _narrate(c: FeatureContribution, n_passages: int) -> str:
    info = _INFO[c.feature]
    scope = f"averaged over {n_passages} passages" if n_passages > 1 else "in this text"
    if c.direction == "neutral":
        effect = "Weighed together with the other measurements, it barely moves the score."
    else:
        side = "AI" if c.direction == "ai" else "human"
        effect = (
            f"Weighed together with the other measurements, it moves the score toward {side}: "
            f"it multiplies the odds by {_odds_phrase(c.evidence)}."
        )
    return (
        f"{info['label']} is {c.value:.2f} {info['unit']} {scope}. Human passages in the training data average "
        f"{c.human_mean:.2f} and AI passages {c.ai_mean:.2f}. {effect}"
    )


class Analyzer:
    def __init__(self, store: ModelStore, max_chars: int) -> None:
        self._store = store
        self._max_chars = max_chars

    def analyze(self, text: str, prior_ai: float | None = None) -> dict[str, Any]:
        if len(text) > self._max_chars:
            raise TextTooLongError(len(text), self._max_chars)

        store = self._store
        started = time.perf_counter()
        score = store.scorer.score(text, prior_ai=prior_ai)  # raises TextTooShortError
        calibrating = time.perf_counter()
        words = tokenize_words(text)
        known_share = store.tables.frequency.known_share(words)
        # The model learned from English only. Text it cannot read is never judged: whatever number it produced means nothing.
        verdict = "uncertain" if known_share < MIN_KNOWN_WORD_SHARE else verdict_for(score.probability_ai)
        n_passages = len(score.passages)
        calibrator = store.calibrator
        passage_probabilities = calibrator.probability(np.array([p.raw_log_odds for p in score.passages]))

        return {
            "word_count": len(words),
            "sentence_count": count_sentences(text),
            "features": score.mean_features,
            "score": {
                "probability_ai": score.probability_ai,
                "percent": round(score.probability_ai * 100, 1),
                "raw_probability_ai": score.raw_probability_ai,
                "interval": None if score.interval is None else {"low": score.interval[0], "high": score.interval[1]},
                "verdict": verdict,
                "verdict_label": _VERDICT_LABELS[verdict],
                "bands": {"likely_human_below": LIKELY_HUMAN_BELOW, "likely_ai_above": LIKELY_AI_ABOVE},
            },
            # Offsets only: the client already has the text, and the response must never echo it.
            "passages": [
                {
                    "start": p.start,
                    "end": p.end,
                    "word_count": p.word_count,
                    "probability_ai": float(probability),
                    "log_odds": round(p.raw_log_odds, _ROUND),
                    "features": {name: round(value, _ROUND) for name, value in p.features.items()},
                    "evidence": {name: round(value, _ROUND) for name, value in (p.evidence or {}).items()},
                }
                for p, probability in zip(score.passages, passage_probabilities, strict=True)
            ],
            "explanation": {
                "prior_ai": score.prior_ai,
                "baseline_log_odds": score.baseline_log_odds,
                "contributions": [asdict(c) for c in score.contributions],
                "families": self._families(score),
                "posterior_log_odds": score.raw_log_odds,
                "calibrated_log_odds": score.calibrated_log_odds,
                "calibration": calibrator.to_dict(),
                "probability_ai": score.probability_ai,
                "n_passages": n_passages,
            },
            # Only words from the model's public table of everyday words are named, never the text itself.
            "words": store.tables.evidence.strongest(words, STRONGEST_WORDS, MIN_WORD_EVIDENCE),
            "narrative": [
                {"feature": c.feature, "label": _INFO[c.feature]["label"], "direction": c.direction, "text": _narrate(c, n_passages)}
                for c in score.contributions
            ],
            "prior_sensitivity": self._prior_sensitivity(score),
            "warnings": self._warnings(len(words), score, passage_probabilities, known_share),
            "reliability": self._reliability(),
            "model": {
                "trained_at": store.artifact.get("trained_at"),
                "source_name": store.artifact.get("source", {}).get("name"),
                "train_rows": store.artifact["split"]["train_rows"],
            },
            "disclaimer": DISCLAIMER,
            "timings_ms": {**score.timings_ms, "calibration": (time.perf_counter() - calibrating) * 1000, "total": (time.perf_counter() - started) * 1000},
        }

    @staticmethod
    def _families(score: TextScore) -> list[dict[str, Any]]:
        """The evidence added up per family of measurements (sentence shape, word choice, voice, punctuation)."""
        return [
            {"key": family["key"], "label": family["label"], "evidence": sum(score.mean_evidence[name] for name in family["features"])}  # type: ignore[union-attr]
            for family in FEATURE_FAMILIES
        ]

    def _prior_sensitivity(self, score: TextScore) -> list[dict[str, float]]:
        """The same evidence under three assumed shares of AI text. A base rate enters Bayes' rule as added log-odds."""
        without_base_rate = score.raw_log_odds - _logit(score.prior_ai)  # the score with the base rate taken out
        rows = []
        for prior in PRIOR_SENSITIVITY:
            log_odds = without_base_rate + _logit(prior)
            rows.append({"prior_ai": prior, "probability_ai": float(expit(self._store.calibrator.apply(np.array([log_odds]))[0]))})
        return rows

    def _reliability(self) -> dict[str, Any]:
        """How good the model is, so the page can say it next to every score."""
        ev = self._store.artifact["evaluation"]
        matched, text = ev["length_matched"], ev["text_level"]
        return {
            "length_matched": {k: matched[k] for k in ("balanced_accuracy", "specificity", "recall", "auc", "band", "n")},
            "text_level": {
                "accuracy": text["confusion"]["accuracy"], "auc": text["auc"], "n": text["n"],
                "recall": text["recall"], "specificity": text["specificity"],
            },
        }

    def _warnings(self, word_count: int, score: TextScore, passage_probabilities: np.ndarray, known_share: float) -> list[dict[str, str]]:
        warnings: list[dict[str, str]] = []
        if known_share < MIN_KNOWN_WORD_SHARE:
            warnings.append({
                "code": "not_english",
                "message": f"Only {known_share:.0%} of the words are ones the model knows. It learned from English text only, so this text "
                "(another language, a code listing or gibberish) cannot be judged and the score means nothing.",
            })
        if word_count < SHORT_TEXT_WORDS:
            warnings.append({
                "code": "short_text",
                "message": f"Only {word_count} words. Averages over so few words are noisy, so treat the score loosely.",
            })

        if len(passage_probabilities) >= MIXED_TEXT_MIN_PASSAGES:
            ai_share = float((passage_probabilities > LIKELY_AI_ABOVE).mean())
            human_share = float((passage_probabilities < LIKELY_HUMAN_BELOW).mean())
            if ai_share >= MIXED_TEXT_SHARE and human_share >= MIXED_TEXT_SHARE:
                warnings.append({
                    "code": "mixed_text",
                    "message": f"The passages disagree: {ai_share:.0%} read as AI and {human_share:.0%} as human. "
                    "The text may mix both kinds of writing, so look at the passages rather than the single score.",
                })

        histograms = self._store.artifact["histograms"]
        outside = [
            _INFO[name]["label"].lower()
            for name, value in score.mean_features.items()
            if not histograms[name]["edges"][0] <= value <= histograms[name]["edges"][-1]
        ]
        if outside:
            warnings.append({
                "code": "outside_training_range",
                "message": "These values are outside the range seen in 98% of the training passages: " + ", ".join(outside)
                + ". The model is extrapolating.",
            })

        moved_the_score = {c.feature: abs(c.evidence) for c in score.contributions}
        confounded = {
            name: r
            for name, r in self._store.artifact.get("length_confound", {}).get("correlation_with_word_count", {}).items()
            if abs(r) >= CONFOUND_CORRELATION and moved_the_score.get(name, 0.0) >= CONFOUND_MIN_EVIDENCE
        }
        if confounded:
            detail = ", ".join(f"{_INFO[n]['label'].lower()} (r = {r:+.2f})" for n, r in confounded.items())
            warnings.append({
                "code": "length_confound",
                "message": "In the training data these measurements strongly track passage length, and they moved this score: " + detail
                + ". Part of the score may reflect length rather than style.",
            })
        return warnings
