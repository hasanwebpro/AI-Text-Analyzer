"""A tiny unigram language model, used for the 'word surprisal' feature.

Surprisal of a word is -log2 P(word): how many bits of surprise it carries. Common words ("the") carry few
bits, rare words many. The average over a passage is a probability-based measure of how predictable the
wording is, in the spirit of the word-probability detectors cited in the proposal ([2]).

ML STEP: feature engineering.
STATS: a unigram probability model with add-one smoothing; surprisal -log2 P (information theory).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


class WordModel:
    """P(w) = (count(w) + 1) / (N + V + 1), with every unseen word sharing the '+1' of the final slot."""

    def __init__(self, counts: Mapping[str, int], total: int, vocab_size: int) -> None:
        self._counts = dict(counts)
        self._total = total
        self._vocab_size = vocab_size
        self._denominator = total + vocab_size + 1
        self._unknown_bits = -math.log2(1 / self._denominator)

    @classmethod
    def fit(cls, token_lists: Iterable[Sequence[str]], max_vocab: int = 20_000) -> WordModel:
        """Counts every word of the study texts and keeps the most common ones."""
        counter: Counter[str] = Counter()
        for tokens in token_lists:
            counter.update(tokens)
        if not counter:
            raise ValueError("Cannot fit a word model on an empty corpus.")
        total, vocab_size = sum(counter.values()), len(counter)
        kept = dict(counter.most_common(max_vocab))  # rarer words are treated as unseen, in training and at scoring time
        return cls(kept, total, vocab_size)

    def vocabulary(self) -> list[str]:
        """The words that were counted."""
        return list(self._counts)

    def surprisal(self, words: Sequence[str]) -> float:
        """Mean bits of surprise per word."""
        if not words:
            raise ValueError("Need at least one word.")
        bits = 0.0
        for w in words:
            count = self._counts.get(w)
            bits += self._unknown_bits if count is None else -math.log2((count + 1) / self._denominator)
        return bits / len(words)

    def known_share(self, words: Sequence[str]) -> float:
        """Share of the words that the model has counted. English text scores near 1; other languages and gibberish near 0."""
        if not words:
            raise ValueError("Need at least one word.")
        return sum(w in self._counts for w in words) / len(words)

    def to_dict(self) -> dict[str, Any]:
        """As saved in the model file."""
        return {"counts": self._counts, "total": self._total, "vocab_size": self._vocab_size}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WordModel:
        """Rebuilds the word model from the saved counts."""
        return cls(data["counts"], int(data["total"]), int(data["vocab_size"]))
