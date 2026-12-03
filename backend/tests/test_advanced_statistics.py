"""Distribution fits, multivariate Gaussian, calibration, ROC/AUC, Holm correction and simulations."""

import math

import numpy as np
import pytest
from scipy import stats as sp

from app.analysis.distributions import best_fit, fit_family, prepare_proportion
from app.analysis.multiple_testing import bonferroni, holm
from app.analysis.simulation import simulate_power, simulate_sampling_distribution
from app.classifiers.gaussian_qda import GaussianQDA
from app.classifiers.naive_bayes import GaussianNaiveBayes
from app.evaluation.calibration import PlattCalibrator, brier_score, expected_calibration_error, log_loss, reliability_bins
from app.evaluation.metrics import auc, bootstrap_interval, roc_curve


def test_sampling_distribution_of_a_constant_measurement_has_zero_skew_not_nan():
    # a measurement that never varies in a group (for example no contractions at all) must not put NaN into the JSON the browser reads
    result = simulate_sampling_distribution(np.full(40, 0.0), n=10, trials=200, seed=1)
    assert result["skewness_of_values"] == 0.0 and result["skewness_of_means"] == 0.0
    assert all(math.isfinite(v) for v in (result["sd_of_means"], result["theoretical_se"], result["mean_of_means"]))


# ---------------------------------------------------------------- distribution fits
def test_lognormal_data_is_best_described_by_lognormal():
    values = np.random.default_rng(1).lognormal(mean=1.0, sigma=0.8, size=3000)
    result = best_fit(values)
    assert result["best"] == "lognormal"
    ks = {f["family"]: f["ks_statistic"] for f in result["fits"]}
    assert ks["lognormal"] < ks["normal"]  # the right family sits closer to the data


def test_fits_report_aic_and_parameters():
    values = np.random.default_rng(2).normal(50, 5, 2000)
    fit = fit_family(values, "normal")
    assert fit["params"]["mean"] == pytest.approx(50, abs=0.5) and fit["params"]["std"] == pytest.approx(5, abs=0.5)
    assert fit["aic"] == pytest.approx(2 * 2 - 2 * fit["log_likelihood"])


def test_families_that_do_not_apply_are_skipped():
    with_zero = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 2.5, 1.5])
    assert fit_family(with_zero, "lognormal") is None
    assert fit_family(np.array([1.5, 2.5, 3.5, 2.0]), "beta") is None  # beta needs values inside (0, 1)


def test_beta_fits_proportions():
    values = np.random.default_rng(3).beta(8, 3, 3000)
    fit = fit_family(values, "beta")
    assert fit is not None and fit["params"]["a"] == pytest.approx(8, rel=0.15)


def test_a_measurement_that_never_varies_has_no_distribution_to_fit():
    # e.g. a group in which no passage has a single contraction: there is no spread, so no curve describes it
    for family in ("normal", "lognormal", "gamma", "beta"):
        assert fit_family(np.full(50, 0.3), family) is None
    assert best_fit(np.zeros(40)) == {"fits": [], "best": None}


def test_a_proportion_is_nudged_off_the_edge_only_when_few_values_sit_on_it():
    few_on_edge = np.concatenate([np.random.default_rng(8).uniform(0.2, 0.9, 99), [1.0]])
    nudged = prepare_proportion(few_on_edge)
    assert nudged.max() < 1.0 and fit_family(nudged, "beta") is not None
    spike_at_zero = np.concatenate([np.zeros(60), np.random.default_rng(9).uniform(0.1, 0.9, 40)])
    assert np.array_equal(prepare_proportion(spike_at_zero), spike_at_zero)  # left alone: no smooth curve describes a spike
    counts = np.array([0.0, 2.5, 7.0, 1.0])  # not a proportion at all
    assert np.array_equal(prepare_proportion(counts), counts)


def test_a_mostly_zero_measurement_still_gets_a_finite_fit():
    # many passages score exactly 0 on a count such as "questions per 100 words"; the fit must not blow up
    values = np.concatenate([np.zeros(180), np.random.default_rng(6).gamma(2.0, 1.5, 20)])
    result = best_fit(values)
    assert result["best"] == "normal"  # zeros rule out the positive-only families
    assert all(math.isfinite(f["aic"]) and math.isfinite(f["ks_statistic"]) for f in result["fits"])


# ---------------------------------------------------------------- multivariate Gaussian (QDA)
def _correlated_data(n=800, rho=0.8, seed=4):
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    human = rng.multivariate_normal([0, 0], cov, n)
    ai = rng.multivariate_normal([1.0, 1.0], cov, n)
    return human, ai


def test_qda_matches_a_hand_computed_log_density():
    human, ai = _correlated_data()
    model = GaussianQDA.fit(("a", "b"), human, ai)
    x = np.array([[0.5, 0.2]])
    expected = (
        sp.multivariate_normal(ai.mean(0), np.cov(ai.T), allow_singular=False).logpdf(x)
        - sp.multivariate_normal(human.mean(0), np.cov(human.T), allow_singular=False).logpdf(x)
    )
    assert model.log_odds(x)[0] == pytest.approx(float(np.squeeze(expected)), abs=1e-3)  # equal priors, tiny ridge


def test_qda_fits_correlated_data_better_than_naive_bayes_by_aic():
    human, ai = _correlated_data()
    X, y = np.vstack([human, ai]), np.array([0] * len(human) + [1] * len(ai))
    nb = GaussianNaiveBayes.fit(("a", "b"), human, ai)
    qda = GaussianQDA.fit(("a", "b"), human, ai)
    nb_aic = 2 * nb.n_parameters - 2 * nb.joint_log_likelihood(X, y)
    qda_aic = 2 * qda.n_parameters - 2 * qda.joint_log_likelihood(X, y)
    assert qda_aic < nb_aic  # the extra covariance parameters earn their keep when features correlate


def test_parameter_counts():
    nb = GaussianNaiveBayes.fit(("a", "b", "c"), np.random.rand(10, 3), np.random.rand(10, 3))
    qda = GaussianQDA.fit(("a", "b", "c"), np.random.rand(10, 3), np.random.rand(10, 3))
    assert nb.n_parameters == 2 * (3 + 3) + 1  # two means and two variances per class plus the prior
    assert qda.n_parameters == 2 * (3 + 6) + 1  # full 3x3 covariance has 6 free values


def test_qda_survives_a_constant_feature():
    human = np.column_stack([np.random.default_rng(5).normal(0, 1, 30), np.zeros(30)])
    ai = np.column_stack([np.random.default_rng(6).normal(1, 1, 30), np.zeros(30)])
    assert np.all(np.isfinite(GaussianQDA.fit(("a", "b"), human, ai).log_odds(np.array([[0.2, 0.0]]))))


# ---------------------------------------------------------------- calibration
def test_platt_recovers_the_true_slope_and_intercept():
    rng = np.random.default_rng(7)
    log_odds = rng.normal(0, 4, 30_000)
    y = (rng.random(30_000) < 1 / (1 + np.exp(-(0.5 * log_odds + 1.0)))).astype(int)
    cal = PlattCalibrator.fit(log_odds, y)
    assert cal.slope == pytest.approx(0.5, abs=0.03) and cal.intercept == pytest.approx(1.0, abs=0.06)


def test_calibration_fixes_an_overconfident_model():
    rng = np.random.default_rng(8)
    true_lo = rng.normal(0, 1.5, 20_000)
    y = (rng.random(20_000) < 1 / (1 + np.exp(-true_lo))).astype(int)
    overconfident = 4 * true_lo
    cal = PlattCalibrator.fit(overconfident, y)
    before = log_loss(1 / (1 + np.exp(-overconfident)), y)
    after = log_loss(cal.probability(overconfident), y)
    assert after < before and cal.slope == pytest.approx(0.25, abs=0.03)


def test_calibrator_is_monotone_and_survives_serialisation():
    cal = PlattCalibrator(slope=0.4, intercept=-0.3)
    xs = np.linspace(-10, 10, 50)
    assert np.all(np.diff(cal.apply(xs)) > 0)
    clone = PlattCalibrator.from_dict(cal.to_dict())
    assert clone.apply(np.array([2.0]))[0] == pytest.approx(cal.apply(np.array([2.0]))[0])


def test_perfectly_separable_scores_give_finite_calibration():
    cal = PlattCalibrator.fit(np.array([-5.0, -4.0, 4.0, 5.0] * 5), np.array([0, 0, 1, 1] * 5))
    assert math.isfinite(cal.slope) and math.isfinite(cal.intercept)


def test_scoring_rules_on_known_values():
    p, y = np.array([0.9, 0.2]), np.array([1, 0])
    assert brier_score(p, y) == pytest.approx(((0.1) ** 2 + (0.2) ** 2) / 2)
    assert log_loss(p, y) == pytest.approx(-(math.log(0.9) + math.log(0.8)) / 2)


def test_reliability_bins_and_ece_for_a_perfectly_calibrated_sample():
    rng = np.random.default_rng(9)
    p = rng.random(40_000)
    y = (rng.random(40_000) < p).astype(int)
    bins = reliability_bins(p, y, edges=np.linspace(0, 1, 11))
    assert sum(b["count"] for b in bins) == 40_000
    assert all(abs(b["mean_predicted"] - b["observed"]) < 0.03 for b in bins if b["count"] > 500)
    assert expected_calibration_error(p, y) < 0.02


# ---------------------------------------------------------------- ROC and AUC
def test_auc_of_the_classic_four_point_example():
    y, s = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert auc(y, s) == pytest.approx(0.75)


def test_auc_extremes_and_ties():
    assert auc(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 4])) == 1.0
    assert auc(np.array([0, 0, 1, 1]), np.array([4, 3, 2, 1])) == 0.0
    assert auc(np.array([0, 1, 0, 1]), np.array([1, 1, 1, 1])) == pytest.approx(0.5)  # all ties


def test_auc_agrees_with_the_mann_whitney_u_statistic():
    rng = np.random.default_rng(10)
    y = rng.integers(0, 2, 500)
    s = rng.normal(y * 0.8, 1)
    u = sp.mannwhitneyu(s[y == 1], s[y == 0]).statistic
    assert auc(y, s) == pytest.approx(u / ((y == 1).sum() * (y == 0).sum()))


def test_roc_curve_runs_from_corner_to_corner_and_has_bounded_size():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 2000)
    fpr, tpr = roc_curve(y, rng.normal(y, 1), max_points=50)
    assert (fpr[0], tpr[0]) == (0.0, 0.0) and (fpr[-1], tpr[-1]) == (1.0, 1.0)
    assert len(fpr) <= 52 and np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)


def test_auc_requires_both_classes():
    with pytest.raises(ValueError):
        auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]))


def test_bootstrap_interval_brackets_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(12)
    y = rng.integers(0, 2, 600)
    s = rng.normal(y * 1.0, 1)
    low, high = bootstrap_interval(auc, y, s, n_boot=300, seed=5)
    assert low < auc(y, s) < high
    assert (low, high) == bootstrap_interval(auc, y, s, n_boot=300, seed=5)


# ---------------------------------------------------------------- multiple testing
def test_holm_adjustment_known_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_bonferroni_multiplies_by_the_number_of_tests_and_caps_at_one():
    assert bonferroni([0.01, 0.4]) == pytest.approx([0.02, 0.8])
    assert bonferroni([0.6, 0.7]) == pytest.approx([1.0, 1.0])


def test_holm_is_never_larger_than_bonferroni():
    p = [0.001, 0.01, 0.02, 0.2]
    assert all(h <= b + 1e-12 for h, b in zip(holm(p), bonferroni(p), strict=True))


# ---------------------------------------------------------------- simulations (the Labs page)
def test_type_one_error_rate_is_about_alpha_when_there_is_no_effect():
    r = simulate_power(effect_size=0.0, n_per_group=30, alpha=0.05, trials=2000, seed=1)
    assert r["empirical_power"] == pytest.approx(0.05, abs=0.025)


def test_power_matches_the_analytic_value_and_grows_with_n():
    small = simulate_power(0.5, 20, 0.05, 2000, seed=2)
    large = simulate_power(0.5, 100, 0.05, 2000, seed=2)
    assert small["empirical_power"] == pytest.approx(small["analytic_power"], abs=0.05)
    assert large["empirical_power"] > small["empirical_power"]
    assert large["analytic_power"] == pytest.approx(0.94, abs=0.03)  # textbook: d = 0.5, n = 100 per group


def test_p_value_histogram_sums_to_the_number_of_trials():
    r = simulate_power(0.3, 40, 0.05, 1000, seed=3)
    assert sum(r["p_value_histogram"]["counts"]) == 1000


def test_power_simulation_is_reproducible_and_validates_its_inputs():
    assert simulate_power(0.4, 30, 0.05, 500, seed=9) == simulate_power(0.4, 30, 0.05, 500, seed=9)
    for bad in ({"effect_size": 9.0}, {"n_per_group": 1}, {"n_per_group": 10_000}, {"alpha": 0.9}, {"trials": 10**6}):
        kwargs = {"effect_size": 0.5, "n_per_group": 20, "alpha": 0.05, "trials": 100, "seed": 1, **bad}
        with pytest.raises(ValueError):
            simulate_power(**kwargs)


def test_sampling_distribution_of_the_mean_shrinks_like_sigma_over_root_n():
    values = np.random.default_rng(13).lognormal(0, 0.9, 2000)  # strongly skewed on purpose
    r = simulate_sampling_distribution(values, n=40, trials=2000, seed=4)
    assert r["sd_of_means"] == pytest.approx(r["theoretical_se"], rel=0.1)
    assert abs(r["skewness_of_means"]) < abs(r["skewness_of_values"])  # the central limit theorem at work


def test_sampling_distribution_validates_and_bins_all_means():
    values = np.arange(100, dtype=float)
    r = simulate_sampling_distribution(values, n=10, trials=500, seed=1)
    assert sum(r["histogram"]["counts"]) == 500
    with pytest.raises(ValueError):
        simulate_sampling_distribution(values, n=0, trials=100, seed=1)
    with pytest.raises(ValueError):
        simulate_sampling_distribution(values, n=10, trials=10**6, seed=1)
