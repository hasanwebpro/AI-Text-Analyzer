"""Welch's two-sample t-test, 95% CI for the difference, and Cohen's d.

Written out by hand (not just ``scipy.stats.ttest_ind``) so each line maps to a formula that can be
explained in class; the tests check the result against SciPy.

    t  = (M1 - M2) / sqrt(s1^2/n1 + s2^2/n2)
    df = (s1^2/n1 + s2^2/n2)^2 / [ (s1^2/n1)^2/(n1-1) + (s2^2/n2)^2/(n2-1) ]   (Welch-Satterthwaite)

ML STEP: exploratory analysis.
STATS: hypothesis testing (H0: equal means), Welch's t-test, degrees of freedom, p-value,
95% confidence interval, effect size (Cohen's d).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sp


@dataclass(frozen=True)
class WelchResult:
    """STATS: everything Welch's t-test gives: t, degrees of freedom, p-value, confidence interval and Cohen's d."""
    mean_1: float
    mean_2: float
    mean_difference: float
    standard_error: float
    t_statistic: float
    degrees_of_freedom: float
    p_value: float
    ci_low: float
    ci_high: float
    confidence_level: float
    alpha: float
    significant: bool
    cohens_d: float
    effect_label: str

    def to_dict(self) -> dict[str, float | bool | str]:
        """As a plain dictionary, for the model file."""
        return asdict(self)


def effect_size_label(d: float) -> str:
    """Cohen's conventional thresholds: 0.2 small, 0.5 medium, 0.8 large."""
    magnitude = abs(d)
    if magnitude < 0.2:
        return "negligible"
    if magnitude < 0.5:
        return "small"
    if magnitude < 0.8:
        return "medium"
    return "large"


def welch_t_test(
    group_1: Sequence[float] | np.ndarray,
    group_2: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> WelchResult:
    """Test H0: mean(group_1) == mean(group_2) against H1: they differ (two-sided)."""
    a = np.asarray(group_1, dtype=float)
    b = np.asarray(group_2, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("Each group needs at least 2 observations.")

    n1, n2 = a.size, b.size
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)

    se = float(np.sqrt(v1 / n1 + v2 / n2))
    diff = float(m1 - m2)
    if se == 0.0:
        # Neither group varies at all (the measurement is constant). The t statistic is undefined (0/0), so report the plain facts
        # instead of NaN: identical constants show no difference, different constants differ with certainty.
        same = diff == 0.0
        return WelchResult(
            mean_1=float(m1), mean_2=float(m2), mean_difference=diff, standard_error=0.0, t_statistic=0.0,
            degrees_of_freedom=float(n1 + n2 - 2), p_value=1.0 if same else 0.0, ci_low=diff, ci_high=diff,
            confidence_level=1.0 - alpha, alpha=alpha, significant=not same, cohens_d=0.0, effect_label="negligible" if same else "large",
        )
    t = diff / se
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    p_value = float(2 * sp.t.sf(abs(t), df))

    confidence = 1.0 - alpha
    margin = float(sp.t.ppf(1 - alpha / 2, df) * se)

    pooled_sd = float(np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)))
    d = diff / pooled_sd

    return WelchResult(
        mean_1=float(m1),
        mean_2=float(m2),
        mean_difference=diff,
        standard_error=se,
        t_statistic=float(t),
        degrees_of_freedom=float(df),
        p_value=p_value,
        ci_low=diff - margin,
        ci_high=diff + margin,
        confidence_level=confidence,
        alpha=alpha,
        significant=p_value < alpha,
        cohens_d=float(d),
        effect_label=effect_size_label(d),
    )
