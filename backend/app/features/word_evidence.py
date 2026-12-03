"""Word evidence: how much more often does each common word appear in AI text than in human text?

This is the method Mosteller and Wallace used in 1964 to settle who wrote the disputed Federalist Papers: count
everyday words ("upon", "while", "by") in texts of known authorship, then let Bayes' theorem weigh a new text.

For a fixed vocabulary of common words, plus one pooled slot for "any other word":

    P(w | group) = (times w appears in the group's texts + 1) / (all words in the group's texts + number of slots)
    evidence(w)  = ln P(w | AI) - ln P(w | human)

The "+1" is add-one (Laplace) smoothing: a word never seen in one group gets a small probability instead of zero,
so one unlucky word cannot produce infinite evidence. A passage's word evidence is the average over its words:
positive when its everyday wording is more typical of the AI texts, negative when more typical of the human ones.

ML STEP: feature engineering.
STATS: conditional probability P(word | author), Laplace smoothing, log likelihood ratio (Bayes).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

GROUPS = ("human", "ai")
DEFAULT_MIN_SHARE = 0.02
RATE_BASE = 10_000


def common_vocabulary(
    token_lists_by_kind: Mapping[str, Iterable[Sequence[str]]], min_share: float = DEFAULT_MIN_SHARE, max_words: int | None = None
) -> list[str]:
    """Words that appear in at least ``min_share`` of the texts of EVERY kind of writing, most frequent first.

    A word that is common in one kind only ("patients", "stocks") tells you the topic, not the writer, so it is left
    out. Numbers are left out too. What remains is everyday vocabulary: the, however, you, important.
    """
    if not token_lists_by_kind:
        raise ValueError("Need the texts of at least one kind of writing.")
    kept: set[str] | None = None
    totals: Counter[str] = Counter()
    for token_lists in token_lists_by_kind.values():
        in_texts: Counter[str] = Counter()
        n_texts = 0
        for tokens in token_lists:
            n_texts += 1
            totals.update(tokens)
            in_texts.update(set(tokens))
        if n_texts == 0:
            raise ValueError("Every kind of writing needs at least one text.")
        common_here = {w for w, n in in_texts.items() if n / n_texts >= min_share and any(ch.isalpha() for ch in w)}
        kept = common_here if kept is None else kept & common_here
    ordered = sorted(kept or (), key=lambda w: (-totals[w], w))
    return ordered if max_words is None else ordered[:max_words]


class WordEvidence:
    """STATS: Bayes on words: how much more often each everyday word appears in AI text than in human text."""
    def __init__(self, vocabulary: Sequence[str], human_counts: Sequence[int], ai_counts: Sequence[int], human_total: int, ai_total: int) -> None:
        if not vocabulary:
            raise ValueError("The vocabulary is empty.")
        if human_total <= 0 or ai_total <= 0:
            raise ValueError("Both groups need at least one word.")
        self.vocabulary = tuple(vocabulary)
        self._counts = {
            "human": dict(zip(self.vocabulary, map(int, human_counts), strict=True)),
            "ai": dict(zip(self.vocabulary, map(int, ai_counts), strict=True)),
        }
        self._totals = {"human": int(human_total), "ai": int(ai_total)}
        self._slots = len(self.vocabulary) + 1  # the vocabulary plus the pooled "any other word" slot
        self._other_counts = {g: self._totals[g] - sum(self._counts[g].values()) for g in GROUPS}
        self._evidence = {w: math.log(self.probability(w, "ai")) - math.log(self.probability(w, "human")) for w in self.vocabulary}
        self._other_evidence = math.log(self._probability_other("ai")) - math.log(self._probability_other("human"))

    @classmethod
    def fit(cls, human_token_lists: Iterable[Sequence[str]], ai_token_lists: Iterable[Sequence[str]], vocabulary: Sequence[str]) -> WordEvidence:
        """Count the vocabulary words in the human texts and in the AI texts."""
        counters = []
        for token_lists in (human_token_lists, ai_token_lists):
            counter: Counter[str] = Counter()
            for tokens in token_lists:
                counter.update(tokens)
            counters.append(counter)
        human, ai = counters
        return cls(vocabulary, [human[w] for w in vocabulary], [ai[w] for w in vocabulary], sum(human.values()), sum(ai.values()))

    # ------------------------------------------------------------------ probabilities and evidence
    def _probability_other(self, group: str) -> float:
        return (self._other_counts[group] + 1) / (self._totals[group] + self._slots)

    def probability(self, word: str, group: str) -> float:
        """Smoothed P(word | group). Every word outside the vocabulary shares one slot."""
        count = self._counts[group].get(word)
        return self._probability_other(group) if count is None else (count + 1) / (self._totals[group] + self._slots)

    def word(self, word: str) -> float:
        """Evidence of one word: ln P(word | AI) - ln P(word | human)."""
        return self._evidence.get(word, self._other_evidence)

    def evidence(self, words: Sequence[str]) -> float:
        """Average evidence per word of a passage."""
        if not words:
            raise ValueError("Need at least one word.")
        return sum(self._evidence.get(w, self._other_evidence) for w in words) / len(words)

    def strongest(self, words: Sequence[str], limit: int = 8, min_evidence: float = 0.0) -> dict[str, Any]:
        """The vocabulary words that pulled a text's average most toward AI and most toward human.

        ``share`` is the word's part of the average: (times used) x (its evidence) / (number of words). A word whose
        evidence is below ``min_evidence`` in size is not worth naming. ``other_share`` holds everything that is not a
        nameable word (the pooled words and the negligible ones), so with no ``limit`` cutting the lists short the shares
        add up to ``evidence(words)``.
        """
        if not words:
            raise ValueError("Need at least one word.")
        n = len(words)
        used = Counter(w for w in words if w in self._evidence)
        entries = [
            {"word": w, "count": c, "evidence": self._evidence[w], "share": c * self._evidence[w] / n}
            for w, c in used.items()
            if abs(self._evidence[w]) >= min_evidence and self._evidence[w] != 0.0
        ]
        toward_ai = sorted((e for e in entries if e["share"] > 0), key=lambda e: (-e["share"], e["word"]))
        toward_human = sorted((e for e in entries if e["share"] < 0), key=lambda e: (e["share"], e["word"]))
        return {
            "ai": toward_ai[:limit],
            "human": toward_human[:limit],
            "other_share": self.evidence(words) - sum(e["share"] for e in entries),
            "vocabulary_words": int(sum(used.values())),
            "total_words": n,
        }

    # ------------------------------------------------------------------ for people and for storage
    def table(self) -> list[dict[str, Any]]:
        """Every vocabulary word with its rate per 10,000 words in each group and its evidence, most AI-leaning first."""
        rows = [
            {
                "word": w,
                "human_per_10k": self._counts["human"][w] / self._totals["human"] * RATE_BASE,
                "ai_per_10k": self._counts["ai"][w] / self._totals["ai"] * RATE_BASE,
                "evidence": self._evidence[w],
            }
            for w in self.vocabulary
        ]
        return sorted(rows, key=lambda r: (-r["evidence"], r["word"]))

    def to_dict(self) -> dict[str, Any]:
        """The word counts, as saved in the model file."""
        return {
            "vocabulary": list(self.vocabulary),
            "human_counts": [self._counts["human"][w] for w in self.vocabulary],
            "ai_counts": [self._counts["ai"][w] for w in self.vocabulary],
            "human_total": self._totals["human"],
            "ai_total": self._totals["ai"],
            "other_evidence": self._other_evidence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WordEvidence:
        """Rebuilds the table from the saved counts."""
        return cls(data["vocabulary"], data["human_counts"], data["ai_counts"], int(data["human_total"]), int(data["ai_total"]))
