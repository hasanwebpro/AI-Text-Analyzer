"""Monte Carlo demonstrations: p-values, power, and the central limit theorem.

Every function is seeded, so a result can be reproduced, and bounded, so a request cannot ask for unlimited work.

ML STEP: not part of training; it is served by the web API for course demonstrations.
STATS: Monte Carlo simulation, Type I error, statistical power, central limit theorem, standard error.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats as sp

MAX_TRIALS = 5000
MIN_TRIALS = 10
MAX_N = 500
_BINS = 20


def _check(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")


def _histogram(values: np.ndarray, bins: int, value_range: tuple[float, float] | None = None) -> dict[str, list[float]]:
    counts, edges = np.histogram(values, bins=bins, range=value_range)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def simulate_power(effect_size: float, n_per_group: int, alpha: float, trials: int, seed: int) -> dict[str, Any]:
    """Run many Welch t-tests on fresh simulated groups whose true gap is ``effect_size`` SDs.

    With no real gap the share of "significant" results equals alpha (the Type I error rate). With a real
    gap the share is the test's power: the chance of detecting it.
    """
    _check("effect_size", effect_size, 0.0, 3.0)
    _check("n_per_group", n_per_group, 2, MAX_N)
    _check("alpha", alpha, 0.001, 0.2)
    _check("trials", trials, MIN_TRIALS, MAX_TRIALS)

    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, (trials, n_per_group))
    b = rng.normal(effect_size, 1.0, (trials, n_per_group))
    p_values = sp.ttest_ind(a, b, axis=1, equal_var=False).pvalue

    df = 2 * n_per_group - 2
    noncentrality = effect_size * np.sqrt(n_per_group / 2)
    t_crit = sp.t.ppf(1 - alpha / 2, df)
    analytic = 1 - sp.nct.cdf(t_crit, df, noncentrality) + sp.nct.cdf(-t_crit, df, noncentrality)

    return {
        "effect_size": effect_size,
        "n_per_group": n_per_group,
        "alpha": alpha,
        "trials": trials,
        "empirical_power": float(np.mean(p_values < alpha)),
        "analytic_power": float(analytic),
        "p_value_histogram": _histogram(p_values, _BINS, (0.0, 1.0)),
    }


def _skewness(values: np.ndarray) -> float:
    """Skewness, or 0 for values that never vary (their skewness is 0/0, and NaN is not valid JSON)."""
    return 0.0 if np.ptp(values) == 0 else float(sp.skew(values))


def simulate_sampling_distribution(values: Sequence[float] | np.ndarray, n: int, trials: int, seed: int) -> dict[str, Any]:
    """Draw ``trials`` samples of size ``n`` from real values and histogram their means.

    Even when the values are skewed, the means pile up in a bell shape whose spread is sigma / sqrt(n).
    """
    data = np.asarray(values, dtype=float)
    if data.size < 2 or not np.all(np.isfinite(data)):
        raise ValueError("Need at least 2 finite values.")
    _check("n", n, 1, MAX_N)
    _check("trials", trials, MIN_TRIALS, MAX_TRIALS)

    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, (trials, n))].mean(axis=1)
    return {
        "n": n,
        "trials": trials,
        "population_mean": float(data.mean()),
        "mean_of_means": float(means.mean()),
        "sd_of_means": float(means.std(ddof=1)),
        "theoretical_se": float(data.std(ddof=1) / np.sqrt(n)),
        "skewness_of_values": _skewness(data),
        "skewness_of_means": _skewness(means),
        "histogram": _histogram(means, 25),
        "values_histogram": _histogram(data, 25),
    }
