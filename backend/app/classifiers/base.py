"""What the rest of the program needs from a classifier, written as small interfaces (Python Protocols).

SOLID:
    Liskov Substitution  GaussianNaiveBayes, GaussianQDA and BoostedModel can all stand wherever a LogOddsModel is
                         expected, so cross-validation compares them with the same code.
    Interface Segregation  each interface is as small as its user needs: cross-validation only needs log_odds;
                         only likelihood-based models have AIC/BIC; only the scorer needs explanations.
    Dependency Inversion  the training and scoring code depend on these interfaces, not on a particular classifier.

A Protocol is checked by shape: a class qualifies by having these methods; it does not need to inherit anything.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class LogOddsModel(Protocol):
    """Anything that can give, for each row of measurements, the log-odds ln(P(AI) / P(human))."""

    def log_odds(self, matrix: np.ndarray) -> np.ndarray:
        """ln(P(AI) / P(human)) for each row of measurements."""


class LikelihoodModel(LogOddsModel, Protocol):
    """A model with a probability density, so it can also be compared by AIC and BIC."""

    @property
    def n_parameters(self) -> int:
        """How many numbers the model fitted (used by AIC and BIC)."""

    def joint_log_likelihood(self, matrix: np.ndarray, labels: np.ndarray) -> float:
        """ln P(measurements and labels) under the model (used by AIC and BIC)."""


class ExplainableModel(LogOddsModel, Protocol):
    """A model whose score can be split into one share per measurement (Shapley values)."""

    @property
    def baseline_log_odds(self) -> float:
        """The score of a typical text: where the explanation starts."""

    def explain_many(self, matrix: np.ndarray, n_permutations: int = 64, seed: int = 0) -> np.ndarray:
        """The Shapley share of every measurement, for every row."""
