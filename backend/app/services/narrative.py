"""Plain-English sentences that explain one measurement's share of the score.

STATS: odds. A Shapley share is in log-odds, so e^|share| says how many times it multiplied the odds.

SOLID: Single Responsibility. Wording lives here, apart from the numbers.
"""

from __future__ import annotations

import math

from app.features.catalog import FEATURE_INFO
from app.inference.scoring import FeatureContribution

_INFO = {f["name"]: f for f in FEATURE_INFO}


def _odds_phrase(evidence: float) -> str:
    factor = math.exp(abs(evidence))
    return f"{factor:.1f}x" if factor < 100 else "more than 100x"


def narrate(c: FeatureContribution, n_passages: int) -> str:
    """One plain sentence about a measurement: its value, the group averages and which way it pushed."""
    info = _INFO[c.feature]
    scope = f"averaged over {n_passages} passages" if n_passages > 1 else "in this text"
    if c.direction == "neutral":
        effect = "Weighed together with the other measurements, it barely moves the score."
    else:
        side = "AI" if c.direction == "ai" else "human"
        effect = (
            f"Weighed together with the other measurements, it moves the score toward {side}: "
            f"it multiplies the odds by {_odds_phrase(c.evidence)}."
        )
    return (
        f"{info['label']} is {c.value:.2f} {info['unit']} {scope}. Human passages in the training data average "
        f"{c.human_mean:.2f} and AI passages {c.ai_mean:.2f}. {effect}"
    )
