"""Which probability distribution describes a feature best? Fit candidates, compare by AIC, check with KS.

The KS statistic D is the largest gap between the data's cumulative curve and the fitted one (smaller is
better). Its textbook p-value is not valid when the parameters were estimated from the same data, so only
D is reported, next to AIC.

ML STEP: exploratory analysis.
STATS: maximum-likelihood fitting, AIC for comparing fits, Kolmogorov-Smirnov distance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats as sp

FAMILIES = ("normal", "lognormal", "gamma", "beta")
BOUNDARY_SHARE_LIMIT = 0.05
_EDGE = 1e-6


def _applicable(values: np.ndarray, family: str) -> bool:
    if family == "normal":
        return True
    if family in ("lognormal", "gamma"):
        return bool(np.all(values > 0))
    return bool(np.all((values > 0) & (values < 1)))  # beta lives on (0, 1)


def fit_family(values: Sequence[float] | np.ndarray, family: str) -> dict[str, Any] | None:
    """Fit one family by maximum likelihood. Returns None when the family cannot describe these values."""
    v = np.asarray(values, dtype=float)
    if not _applicable(v, family) or _is_constant(v):
        return None  # a sample with no spread has no distribution to fit
    try:
        with np.errstate(all="ignore"):
            if family == "normal":
                mean, std = sp.norm.fit(v)
                dist, params = sp.norm(mean, std), {"mean": float(mean), "std": float(std)}
            elif family == "lognormal":
                shape, _, scale = sp.lognorm.fit(v, floc=0)
                dist, params = sp.lognorm(shape, 0, scale), {"mu": float(np.log(scale)), "sigma": float(shape)}
            elif family == "gamma":
                shape, _, scale = sp.gamma.fit(v, floc=0)
                dist, params = sp.gamma(shape, 0, scale), {"shape": float(shape), "scale": float(scale)}
            else:
                a, b, _, _ = sp.beta.fit(v, floc=0, fscale=1)
                dist, params = sp.beta(a, b), {"a": float(a), "b": float(b)}
            log_likelihood = float(np.sum(dist.logpdf(v)))
            ks_statistic = float(sp.kstest(v, dist.cdf).statistic)
    except (ValueError, RuntimeError, FloatingPointError):
        return None  # the optimiser could not fit this family to these values (scipy's FitError is a RuntimeError)
    if not (np.isfinite(log_likelihood) and np.isfinite(ks_statistic) and all(np.isfinite(p) for p in params.values())):
        return None

    n_parameters = 2
    return {
        "family": family,
        "params": params,
        "log_likelihood": log_likelihood,
        "aic": 2 * n_parameters - 2 * log_likelihood,
        "ks_statistic": ks_statistic,
    }


def _is_constant(values: np.ndarray) -> bool:
    return bool(np.ptp(values) <= 1e-12 * max(1.0, float(np.abs(values).max())))


def clip_to_open_unit_interval(values: np.ndarray) -> np.ndarray:
    """A proportion of exactly 0 or 1 cannot be fitted by a beta curve; nudge it inside (0, 1)."""
    return np.clip(values, _EDGE, 1 - _EDGE)


def prepare_proportion(values: np.ndarray) -> np.ndarray:
    """Nudge a proportion off 0 and 1 so the beta family can be tried, but only when few values sit exactly on the edge.

    When many do (most passages have no question mark at all), the data has a spike that no smooth curve describes; nudging
    it would let a curve "win" by piling its probability on the spike. Those samples are left alone, so only the normal is
    fitted, as a rough reference with an honestly large KS distance.
    """
    v = np.asarray(values, dtype=float)
    inside_unit_interval = v.min() >= 0 and v.max() <= 1
    on_the_edge = float(np.mean((v <= 0) | (v >= 1)))
    return clip_to_open_unit_interval(v) if inside_unit_interval and on_the_edge < BOUNDARY_SHARE_LIMIT else v


def best_fit(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Every family that can describe the values, and the one with the lowest AIC (None when the values never vary)."""
    fits = [f for family in FAMILIES if (f := fit_family(values, family)) is not None]
    return {"fits": fits, "best": min(fits, key=lambda f: f["aic"])["family"] if fits else None}
