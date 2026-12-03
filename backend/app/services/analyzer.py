"""Use case: score one text and explain the score. This is the heart of the web app.

ML STEP: inference (deployment): the trained model is applied to a new text.

    text -> TextScorer (inference/) -> verdict + warnings + explanations -> one response for the page

SOLID: Single Responsibility. The analyzer only orchestrates: statistics live in features/, classifiers/ and
inference/; the verdict rule in verdict.py; warning rules in result_warnings.py; wording in narrative.py.
Dependency Inversion: it receives the loaded model (ModelStore) instead of loading files itself.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from typing import Any

import numpy as np
from scipy.special import expit

from app.features.catalog import FEATURE_FAMILIES, FEATURE_INFO
from app.features.text_features import count_sentences, tokenize_words
from app.inference.scoring import TextScore
from app.services.model_store import ModelStore
from app.services.narrative import narrate
from app.services.result_warnings import ResultFacts, warnings_for
from app.services.verdict import LIKELY_AI_ABOVE, LIKELY_HUMAN_BELOW, VERDICT_LABELS, judge, verdict_for

__all__ = ["Analyzer", "TextTooLongError", "verdict_for"]

PRIOR_SENSITIVITY = (0.1, 0.5, 0.9)  # "what if only 10% / half / 90% of texts were AI?"
STRONGEST_WORDS = 10
MIN_WORD_EVIDENCE = 0.1  # a word used about equally by both groups (under 10% apart) is not worth naming
_ROUND = 4  # decimals kept for per-passage numbers, to keep long documents' responses small
_INFO = {f["name"]: f for f in FEATURE_INFO}

DISCLAIMER = (
    "This score is a statistical estimate, not proof. It must never be used on its own to accuse anyone "
    "of using AI."
)


class TextTooLongError(ValueError):
    """The text is longer than the server accepts."""
    def __init__(self, length: int, max_chars: int) -> None:
        super().__init__(f"Text has {length} characters; the limit is {max_chars}.")
        self.length, self.max_chars = length, max_chars


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class Analyzer:
    """One request from start to finish: score the text, then add the verdict, explanation, words and warnings."""
    def __init__(self, store: ModelStore, max_chars: int) -> None:
        self._store = store
        self._max_chars = max_chars

    def analyze(self, text: str, prior_ai: float | None = None) -> dict[str, Any]:
        """Score ``text`` and return everything the results page shows.

        Raises:
            TextTooLongError: over the configured limit.
            TextTooShortError: too few words for statistics to mean anything.
        """
        if len(text) > self._max_chars:
            raise TextTooLongError(len(text), self._max_chars)

        store = self._store
        started = time.perf_counter()
        score = store.scorer.score(text, prior_ai=prior_ai)  # raises TextTooShortError
        calibrating = time.perf_counter()
        words = tokenize_words(text)
        known_share = store.tables.frequency.known_share(words)
        verdict = judge(score.probability_ai, known_share)
        n_passages = len(score.passages)
        calibrator = store.calibrator
        passage_probabilities = calibrator.probability(np.array([p.raw_log_odds for p in score.passages]))
        facts = ResultFacts(
            word_count=len(words),
            score=score,
            passage_probabilities=passage_probabilities,
            known_word_share=known_share,
            histograms=store.artifact["histograms"],
            length_correlations=store.artifact.get("length_confound", {}).get("correlation_with_word_count", {}),
        )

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
                "verdict_label": VERDICT_LABELS[verdict],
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
                {"feature": c.feature, "label": _INFO[c.feature]["label"], "direction": c.direction, "text": narrate(c, n_passages)}
                for c in score.contributions
            ],
            "prior_sensitivity": self._prior_sensitivity(score),
            "warnings": warnings_for(facts),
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
        """STATS: Bayes' theorem. The same evidence under three assumed shares of AI text (base rates)."""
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
