"""Scoring a whole text: split into passages, score each with the boosted model, average, calibrate, add an interval."""

import math

import numpy as np
import pytest

from app.classifiers.boosted_trees import BoostedModel
from app.evaluation.calibration import PlattCalibrator
from app.features.passages import split_into_passages
from app.features.text_features import FEATURE_NAMES, TextTooShortError, extract_features
from app.features.word_evidence import WordEvidence
from app.features.word_model import WordModel
from app.features.word_tables import WordTables
from app.inference.scoring import TextScorer


def _text(n_sentences: int, words_per: int = 12) -> str:
    return " ".join(" ".join(f"w{s}x{i}" for i in range(words_per)) + "." for s in range(n_sentences))


@pytest.fixture(scope="module")
def parts():
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "the", "dog", "ran", "far", "away", "from", "home", "quickly", "today"]
    tables = WordTables(WordModel.fit([words * 5, words * 3]), WordEvidence.fit([words * 5], [words * 3], ["the", "and", "then"]))
    # a model trained on features of real synthetic passages: long steady sentences are "AI", short ragged ones "human"
    rng = np.random.default_rng(4)
    rows, y = [], []
    for label in (0, 1):
        for _ in range(150):
            n = int(rng.integers(8, 14)) if label else int(rng.integers(3, 20))
            text = " ".join(" ".join(f"w{i}" for i in range(n)) + "." for _ in range(4))
            f = extract_features(text, tables, min_words=1)
            rows.append([f[name] for name in FEATURE_NAMES])
            y.append(label)
    model = BoostedModel.fit(FEATURE_NAMES, np.array(rows), np.array(y), seed=1, max_iter=60)
    group_means = {
        n: (
            float(np.mean([r[i] for r, label in zip(rows, y, strict=True) if label == 0])),
            float(np.mean([r[i] for r, label in zip(rows, y, strict=True) if label == 1])),
        )
        for i, n in enumerate(FEATURE_NAMES)
    }
    return model, tables, group_means


def _scorer(parts, slope=1.0, intercept=0.0):
    model, tables, means = parts
    return TextScorer(model, PlattCalibrator(slope, intercept), tables, min_words=20, passage_words=40, group_means=means, train_prior=0.5)


def test_a_short_text_is_a_single_passage_with_no_interval(parts):
    r = _scorer(parts).score(_text(3))  # 36 words
    assert len(r.passages) == 1 and r.interval is None
    assert 0.0 < r.probability_ai < 1.0


def test_a_long_text_is_split_and_gets_a_confidence_interval(parts):
    r = _scorer(parts).score(_text(30))  # 360 words -> about 8 passages
    assert len(r.passages) >= 3
    low, high = r.interval
    assert low <= r.probability_ai <= high


def test_passage_offsets_point_into_the_text_and_are_ordered(parts):
    text = _text(30)
    r = _scorer(parts).score(text)
    assert all(0 <= p.start < p.end <= len(text) for p in r.passages)
    assert all(r.passages[i].end <= r.passages[i + 1].start for i in range(len(r.passages) - 1))
    assert all(p.word_count >= 20 for p in r.passages)


def test_the_text_score_is_the_mean_of_its_passage_scores(parts):
    r = _scorer(parts).score(_text(30))
    assert r.raw_log_odds == pytest.approx(np.mean([p.raw_log_odds for p in r.passages]))


def test_baseline_plus_evidence_equals_the_text_score_exactly(parts):
    r = _scorer(parts).score(_text(30))
    assert r.baseline_log_odds + sum(r.mean_evidence.values()) == pytest.approx(r.raw_log_odds, abs=1e-6)
    assert set(r.mean_evidence) == set(FEATURE_NAMES) and len(r.contributions) == len(FEATURE_NAMES)


def test_each_contribution_carries_the_value_and_the_group_averages(parts):
    r = _scorer(parts).score(_text(6))
    c = next(c for c in r.contributions if c.feature == "avg_sentence_length")
    assert c.value == pytest.approx(r.mean_features["avg_sentence_length"])
    assert c.human_mean > 0 and c.ai_mean > 0 and c.direction in {"ai", "human", "neutral"}


def test_calibration_is_applied_after_averaging(parts):
    r = _scorer(parts, slope=0.5, intercept=-0.2).score(_text(30))
    assert r.calibrated_log_odds == pytest.approx(0.5 * r.raw_log_odds - 0.2)
    assert r.probability_ai == pytest.approx(1 / (1 + math.exp(-r.calibrated_log_odds)))
    assert r.raw_probability_ai == pytest.approx(1 / (1 + math.exp(-r.raw_log_odds)))


def test_a_different_base_rate_shifts_the_score_by_the_difference_in_log_odds(parts):
    s = _scorer(parts)
    base, shifted = s.score(_text(6)), s.score(_text(6), prior_ai=0.9)
    assert shifted.raw_log_odds - base.raw_log_odds == pytest.approx(math.log(0.9 / 0.1), abs=1e-9)  # the training base rate is 0.5


def test_scoring_without_the_explanation_gives_the_same_score_faster(parts):
    s = _scorer(parts)
    full, quick = s.score(_text(30)), s.score(_text(30), explain=False)
    assert quick.raw_log_odds == pytest.approx(full.raw_log_odds) and quick.contributions == ()
    assert all(p.evidence is None for p in quick.passages)


def test_too_short_text_is_rejected(parts):
    with pytest.raises(TextTooShortError):
        _scorer(parts).score("Only a few words here.")


def test_score_reports_how_long_each_stage_really_took(parts):
    r = _scorer(parts).score(_text(30))
    assert set(r.timings_ms) == {"passages", "features", "evidence"}
    assert all(isinstance(v, float) and v >= 0 for v in r.timings_ms.values())
    assert r.timings_ms["features"] > 0 and r.timings_ms["evidence"] > 0


def test_every_passage_is_explained_so_long_documents_stay_exact(parts):
    r = _scorer(parts).score(_text(400))  # about 100 passages
    assert len(r.passages) > 40 and len(split_into_passages(_text(400), 40)) == len(r.passages)
    assert r.baseline_log_odds + sum(r.mean_evidence.values()) == pytest.approx(r.raw_log_odds, abs=1e-6)


def test_each_passage_carries_its_own_exact_explanation(parts):
    r = _scorer(parts).score(_text(30), prior_ai=0.3)
    for p in r.passages:
        assert set(p.evidence) == set(FEATURE_NAMES)
        assert r.baseline_log_odds + sum(p.evidence.values()) == pytest.approx(p.raw_log_odds, abs=1e-6)
    for name in FEATURE_NAMES:  # the text's evidence is the average of its passages' evidence
        assert r.mean_evidence[name] == pytest.approx(np.mean([p.evidence[name] for p in r.passages]))


def test_long_documents_use_fewer_feature_orders_per_passage_so_the_work_stays_bounded():
    from app.inference.scoring import shapley_orders

    assert shapley_orders(1) == shapley_orders(40) == 32  # short and medium texts get the full number of orders
    assert shapley_orders(100) == 12  # the same total budget spread over more passages
    assert shapley_orders(5000) == 8  # never fewer than this: each passage's shares must still be meaningful
