"""Descriptive statistics for one group of feature values.

ML STEP: exploratory analysis.
STATS: mean, median, sample standard deviation (n - 1), quartiles, range, skewness.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sp


@dataclass(frozen=True)
class Descriptive:
    """STATS: summary of one set of numbers: centre, spread and shape."""
    n: int
    mean: float
    median: float
    std: float  # sample standard deviation (divides by n - 1)
    minimum: float
    q1: float
    q3: float
    maximum: float
    skewness: float

    def to_dict(self) -> dict[str, float]:
        """As a plain dictionary, for the model file."""
        return asdict(self)


def describe(values: Sequence[float] | np.ndarray) -> Descriptive:
    """Mean, median, SD, quartiles, range and skewness of ``values``."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        raise ValueError("Need at least 2 values to describe a sample.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Values must be finite numbers.")
    q1, median, q3 = np.percentile(arr, [25, 50, 75])
    varies = arr.size > 2 and float(np.ptp(arr)) > 0.0  # skewness divides by the spread: undefined for a constant sample
    return Descriptive(
        n=int(arr.size),
        mean=float(arr.mean()),
        median=float(median),
        std=float(arr.std(ddof=1)),
        minimum=float(arr.min()),
        q1=float(q1),
        q3=float(q3),
        maximum=float(arr.max()),
        skewness=float(sp.skew(arr, bias=False)) if varies else 0.0,
    )
