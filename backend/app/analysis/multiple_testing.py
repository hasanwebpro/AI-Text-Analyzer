"""Running several hypothesis tests at once makes a false positive more likely; adjust the p-values.

With m tests at the 5% level, the chance of at least one false positive is 1 - 0.95^m (about 26% for m = 6).

ML STEP: exploratory analysis.
STATS: family-wise error rate, Bonferroni and Holm corrections.
"""

from __future__ import annotations

from collections.abc import Sequence


def bonferroni(p_values: Sequence[float]) -> list[float]:
    """Multiply every p-value by the number of tests (simple, conservative)."""
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down method: never less powerful than Bonferroni and just as safe."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted
