"""Business rule: turn a probability into a verdict a person can act on.

STATS: a decision threshold with a "cannot tell" band. A score near 50% means the evidence is balanced, so no side
is chosen.

SOLID: Single Responsibility. The only place that decides what a score means; change the bands here.
"""

from __future__ import annotations

LIKELY_HUMAN_BELOW = 0.35
LIKELY_AI_ABOVE = 0.65
# English text knows 0.82 to 1.0 of its words in the model's vocabulary; other languages and gibberish 0.0 to 0.36.
MIN_KNOWN_WORD_SHARE = 0.6

VERDICT_LABELS = {"likely_human": "Likely human-written", "uncertain": "Can't tell", "likely_ai": "Likely AI-generated"}


def verdict_for(probability_ai: float) -> str:
    """Likely human, likely AI, or "can't tell" in the middle band."""
    if probability_ai < LIKELY_HUMAN_BELOW:
        return "likely_human"
    if probability_ai > LIKELY_AI_ABOVE:
        return "likely_ai"
    return "uncertain"


def judge(probability_ai: float, known_word_share: float) -> str:
    """The model learned from English only. Text it cannot read is never judged: whatever number it produced means nothing."""
    return "uncertain" if known_word_share < MIN_KNOWN_WORD_SHARE else verdict_for(probability_ai)
