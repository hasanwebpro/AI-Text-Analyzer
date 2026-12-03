"""Descriptive statistics and Welch's two-sample t-test (Montgomery & Runger ch. 10)."""

import numpy as np
import pytest
from scipy import stats as sp

from app.analysis.descriptive import describe
from app.analysis.hypothesis import welch_t_test


def test_describe_known_sample():
    d = describe([2, 4, 4, 4, 5, 5, 7, 9])
    assert d.n == 8
    assert d.mean == pytest.approx(5.0)
    assert d.median == pytest.approx(4.5)
    assert d.std == pytest.approx(np.std([2, 4, 4, 4, 5, 5, 7, 9], ddof=1))  # sample SD (n-1)
    assert d.minimum == 2 and d.maximum == 9
    assert d.q1 == pytest.approx(4.0) and d.q3 == pytest.approx(5.5)


def test_describe_rejects_too_few_values():
    with pytest.raises(ValueError):
        describe([1.0])


def test_describe_ignores_nothing_but_rejects_non_finite():
    with pytest.raises(ValueError):
        describe([1.0, float("nan"), 3.0])


def test_a_sample_that_never_varies_has_zero_spread_and_zero_skew_not_nan():
    d = describe([0.0] * 12)  # e.g. no passage in the group has a single question mark
    assert d.std == 0.0 and d.skewness == 0.0 and d.q1 == d.median == d.q3 == 0.0


def test_welch_matches_scipy_reference():
    rng = np.random.default_rng(7)
    human = rng.normal(15.0, 5.0, 400)
    ai = rng.normal(13.0, 2.0, 300)  # unequal variances and sizes: the case Welch exists for
    r = welch_t_test(human, ai)
    ref = sp.ttest_ind(human, ai, equal_var=False)
    assert r.t_statistic == pytest.approx(ref.statistic, rel=1e-9)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-6)
    assert r.degrees_of_freedom == pytest.approx(ref.df, rel=1e-9)


def test_welch_confidence_interval_contains_true_difference_and_matches_scipy():
    rng = np.random.default_rng(11)
    a = rng.normal(10, 3, 500)
    b = rng.normal(9, 3, 500)
    r = welch_t_test(a, b)
    ref_ci = sp.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    assert r.mean_difference == pytest.approx(a.mean() - b.mean())
    assert r.ci_low == pytest.approx(ref_ci.low, rel=1e-9)
    assert r.ci_high == pytest.approx(ref_ci.high, rel=1e-9)
    assert r.ci_low < r.mean_difference < r.ci_high


def test_cohens_d_uses_pooled_standard_deviation():
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [3.0, 4.0, 5.0, 6.0, 7.0]
    r = welch_t_test(a, b)
    pooled_sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)  # equal n
    assert r.cohens_d == pytest.approx((np.mean(a) - np.mean(b)) / pooled_sd)
    assert r.cohens_d == pytest.approx(-2 / np.sqrt(2.5))


def test_significance_flag_follows_alpha():
    rng = np.random.default_rng(3)
    same_a = rng.normal(0, 1, 200)
    same_b = rng.normal(0, 1, 200)
    assert welch_t_test(same_a, same_b, alpha=0.001).significant is False
    far = welch_t_test(same_a, same_b + 3.0)
    assert far.significant is True and far.p_value < 1e-10


def test_tiny_difference_with_huge_n_is_significant_but_small_effect():
    # The proposal's point: p-value alone misleads at large n, so effect size is reported too.
    rng = np.random.default_rng(5)
    a = rng.normal(10.00, 1, 200_000)
    b = rng.normal(10.03, 1, 200_000)
    r = welch_t_test(a, b)
    assert r.significant is True
    assert abs(r.cohens_d) < 0.1
    assert r.effect_label == "negligible"


@pytest.mark.parametrize(
    "d,label",
    [(0.05, "negligible"), (-0.3, "small"), (0.6, "medium"), (-1.1, "large")],
)
def test_effect_size_labels_follow_cohen_conventions(d, label):
    from app.analysis.hypothesis import effect_size_label

    assert effect_size_label(d) == label


def test_welch_rejects_groups_smaller_than_two():
    with pytest.raises(ValueError):
        welch_t_test([1.0], [1.0, 2.0])


def test_two_constant_groups_give_a_clean_no_difference_result_not_nan():
    # a measurement that never varies (for example no contractions anywhere) must not produce NaN, which JSON and browsers cannot carry
    r = welch_t_test([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    assert r.p_value == 1.0 and r.t_statistic == 0.0 and r.significant is False
    assert r.cohens_d == 0.0 and r.effect_label == "negligible"
    assert r.ci_low == r.ci_high == 0.0


def test_two_constant_but_different_groups_are_maximally_different():
    r = welch_t_test([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert r.p_value == 0.0 and r.significant is True and r.mean_difference == pytest.approx(-1.0)
