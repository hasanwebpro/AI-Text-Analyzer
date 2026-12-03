"""Bayes' theorem for one event F.

    P(A | F) = P(F | A) * P(A) / P(F)
    P(F)     = P(F | A) * P(A) + P(F | not A) * (1 - P(A))        (law of total probability)

ML STEP: exploratory analysis; also served by the web API (/bayes-calculations).
STATS: conditional probability, law of total probability, Bayes' theorem.
SOLID: Single Responsibility (one theorem, no input/output).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BayesResult:
    """STATS: every part of Bayes' theorem, kept so the page can show each one."""
    p_f_given_a: float
    p_f_given_not_a: float
    prior_a: float
    p_f: float
    posterior: float

    def to_dict(self) -> dict[str, float]:
        """As a plain dictionary, for the JSON answer."""
        return asdict(self)


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}.")


def bayes_posterior(p_f_given_a: float, p_f_given_not_a: float, prior_a: float) -> BayesResult:
    """Return P(A | F) from the likelihoods and the prior."""
    _check_probability("p_f_given_a", p_f_given_a)
    _check_probability("p_f_given_not_a", p_f_given_not_a)
    _check_probability("prior_a", prior_a)

    p_f = p_f_given_a * prior_a + p_f_given_not_a * (1.0 - prior_a)
    if p_f == 0.0:
        raise ValueError("P(F) is 0, so P(A | F) is undefined: F can never happen under these inputs.")

    return BayesResult(
        p_f_given_a=p_f_given_a,
        p_f_given_not_a=p_f_given_not_a,
        prior_a=prior_a,
        p_f=p_f,
        posterior=p_f_given_a * prior_a / p_f,
    )
