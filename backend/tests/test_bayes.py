"""Bayes' theorem and the Gaussian Naive Bayes score (proposal section 5, steps 5 and 6)."""

import math

import numpy as np
import pytest

from app.analysis.bayes import bayes_posterior
from app.classifiers.naive_bayes import EVIDENCE_CAP, GaussianNaiveBayes


# ---------------------------------------------------------------- single-feature Bayes
def test_proposal_worked_example_gives_0_70():
    # 70% of AI texts and 30% of human texts show F, half of all texts are AI.
    r = bayes_posterior(p_f_given_a=0.70, p_f_given_not_a=0.30, prior_a=0.50)
    assert r.posterior == pytest.approx(0.70)
    assert r.p_f == pytest.approx(0.50)  # law of total probability


def test_prior_matters_when_evidence_is_weak():
    r = bayes_posterior(0.55, 0.45, prior_a=0.10)
    assert r.posterior < 0.15  # a low base rate keeps the posterior low


def test_bayes_rejects_probabilities_outside_unit_interval():
    with pytest.raises(ValueError):
        bayes_posterior(1.2, 0.3, 0.5)
    with pytest.raises(ValueError):
        bayes_posterior(0.5, 0.3, -0.1)


def test_bayes_rejects_zero_evidence():
    with pytest.raises(ValueError):
        bayes_posterior(0.0, 0.0, 0.5)  # P(F) = 0: posterior undefined


# ---------------------------------------------------------------- Gaussian Naive Bayes
NAMES = ("f1", "f2")


@pytest.fixture
def model() -> GaussianNaiveBayes:
    # human ~ N(10, 2), AI ~ N(20, 2) on f1; both features identical in shape so the maths is easy to check
    human = np.array([[8.0, 8.0], [10.0, 10.0], [12.0, 12.0], [10.0, 10.0]])
    ai = np.array([[18.0, 18.0], [20.0, 20.0], [22.0, 22.0], [20.0, 20.0]])
    return GaussianNaiveBayes.fit(NAMES, human, ai)


def test_fit_learns_class_means_stds_and_priors(model):
    assert model.prior_ai == pytest.approx(0.5)
    assert model.params["human"]["f1"].mean == pytest.approx(10.0)
    assert model.params["ai"]["f1"].mean == pytest.approx(20.0)
    assert model.params["human"]["f1"].std == pytest.approx(np.std([8, 10, 12, 10], ddof=1))


def test_prior_comes_from_group_sizes():
    human = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    ai = np.array([[10.0], [11.0], [12.0]])
    m = GaussianNaiveBayes.fit(("f",), human, ai)
    assert m.prior_ai == pytest.approx(3 / 9)


def test_midpoint_has_no_evidence_and_posterior_equals_prior(model):
    e = model.explain({"f1": 15.0, "f2": 15.0})
    assert e.probability_ai == pytest.approx(0.5, abs=1e-9)
    assert all(abs(c.log_likelihood_ratio) < 1e-9 for c in e.contributions)


def test_posterior_log_odds_is_prior_plus_sum_of_evidence(model):
    e = model.explain({"f1": 17.0, "f2": 13.0})
    expected = e.prior_log_odds + sum(c.log_likelihood_ratio for c in e.contributions)
    assert e.posterior_log_odds == pytest.approx(expected)
    assert e.probability_ai == pytest.approx(1 / (1 + math.exp(-expected)))


def test_ai_like_value_points_towards_ai_and_human_like_towards_human(model):
    ai_like = model.explain({"f1": 20.0, "f2": 20.0})
    human_like = model.explain({"f1": 10.0, "f2": 10.0})
    assert ai_like.probability_ai > 0.99
    assert human_like.probability_ai < 0.01


def test_log_likelihood_ratio_matches_hand_calculation():
    # N(10, s) vs N(20, s) with equal s: LLR(x) = ((x-10)^2 - (x-20)^2) / (2 s^2)
    human = np.array([[8.0], [10.0], [12.0]])
    ai = np.array([[18.0], [20.0], [22.0]])
    m = GaussianNaiveBayes.fit(("f",), human, ai, evidence_cap=None)
    s = 2.0
    x = 17.0
    expected = ((x - 10) ** 2 - (x - 20) ** 2) / (2 * s**2)
    c = m.explain({"f": x}).contributions[0]
    assert c.log_likelihood_ratio == pytest.approx(expected)


def test_evidence_cap_limits_single_feature_influence():
    human = np.array([[8.0], [10.0], [12.0]])
    ai = np.array([[18.0], [20.0], [22.0]])
    m = GaussianNaiveBayes.fit(("f",), human, ai)
    c = m.explain({"f": 1000.0}).contributions[0]
    assert c.log_likelihood_ratio == pytest.approx(EVIDENCE_CAP)
    assert c.raw_log_likelihood_ratio > EVIDENCE_CAP
    assert c.capped is True


def test_prior_override_shifts_posterior_in_the_expected_direction(model):
    neutral = model.explain({"f1": 15.0, "f2": 15.0}, prior_ai=0.8)
    assert neutral.probability_ai == pytest.approx(0.8)
    assert neutral.prior_ai == pytest.approx(0.8)


def test_zero_variance_feature_does_not_crash():
    human = np.array([[5.0], [5.0], [5.0]])
    ai = np.array([[9.0], [9.0], [9.0]])
    m = GaussianNaiveBayes.fit(("f",), human, ai)
    e = m.explain({"f": 9.0})
    assert math.isfinite(e.probability_ai) and e.probability_ai > 0.5


def test_missing_or_unknown_feature_is_rejected(model):
    with pytest.raises(KeyError):
        model.explain({"f1": 1.0})  # f2 missing


def test_serialisation_round_trip_preserves_scores(model):
    clone = GaussianNaiveBayes.from_dict(model.to_dict())
    x = {"f1": 14.0, "f2": 17.5}
    assert clone.explain(x).probability_ai == pytest.approx(model.explain(x).probability_ai)


def test_fit_requires_enough_rows_in_each_class():
    with pytest.raises(ValueError):
        GaussianNaiveBayes.fit(("f",), np.array([[1.0]]), np.array([[2.0], [3.0]]))


def test_vectorised_log_odds_matches_explain_row_by_row(model):
    rng = np.random.default_rng(0)
    rows = rng.uniform(0, 30, size=(25, 2))
    vectorised = model.log_odds(rows)
    one_by_one = [model.explain(dict(zip(NAMES, r, strict=True))).posterior_log_odds for r in rows]
    assert vectorised == pytest.approx(one_by_one)


def test_vectorised_log_odds_respects_prior_override_and_cap(model):
    rows = np.array([[100.0, 100.0], [15.0, 15.0]])
    shifted = model.log_odds(rows, prior_ai=0.9)
    assert shifted[1] == pytest.approx(math.log(0.9 / 0.1), abs=1e-9)  # no evidence at the midpoint
    assert shifted[0] == pytest.approx(math.log(9) + 2 * EVIDENCE_CAP)  # both features capped
