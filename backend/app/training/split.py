"""ML STEP: split the data BEFORE anything is learned.

A model is judged on texts it has never seen. If any statistic were learned from the test texts, the reported accuracy
would be too good to be true (data leakage).

STATS: stratified random sampling. Each stratum (kind of writing x human/AI) is split in the same proportion, so the
study set and the test set look alike. Every function takes a seed, so the split is random but repeatable.

SOLID: Single Responsibility. This module only decides which text goes where.
"""

from __future__ import annotations

import numpy as np


def stratified_split(
    labels: np.ndarray, test_size: float, seed: int, strata: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Random split that keeps the proportions of every stratum (by default human/AI, or kind x human/AI) in both parts.

    Returns (study indices, test indices), both sorted.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")
    rng = np.random.default_rng(seed)
    groups = labels if strata is None else strata
    test_parts = []
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        rng.shuffle(idx)
        test_parts.append(idx[: int(round(len(idx) * test_size))])  # the same share of every stratum goes to the test set
    test_idx = np.sort(np.concatenate(test_parts))
    train_idx = np.setdiff1d(np.arange(len(labels)), test_idx)
    return train_idx, test_idx


def assign_folds(y: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """A fold number for every study text, with human and AI texts spread evenly over the folds.

    STATS: k-fold cross-validation. Each fold is scored by a model fitted on the other k-1 folds.
    """
    rng = np.random.default_rng(seed + 1)
    fold_of = np.empty(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % folds  # deal the shuffled texts round-robin into the folds
    return fold_of
