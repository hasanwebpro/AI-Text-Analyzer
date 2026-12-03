"""ML STEP: turn the study texts into the numbers every later step uses (feature engineering applied to the data).

    texts -> passages of about 40 words -> 18 measurements per passage -> samples and weights for fitting

STATS: cross-fitting. The everyday-word table is learned from the texts' own labels, so a study text is measured with
a table counted WITHOUT its fold; otherwise its label would leak into its own measurement.

SOLID: Single Responsibility. This module only prepares data; it does not describe, fit or judge anything.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.features.passages import split_into_passages
from app.features.text_features import (
    FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    TABLE_FEATURE_NAMES,
    TextTooShortError,
    style_features,
    tokenize_words,
)
from app.features.word_evidence import WordEvidence, common_vocabulary
from app.features.word_model import WordModel
from app.features.word_tables import WordTables

_STYLE_COLUMNS = [FEATURE_NAMES.index(n) for n in STYLE_FEATURE_NAMES]
_TABLE_COLUMNS = [FEATURE_NAMES.index(n) for n in TABLE_FEATURE_NAMES]


@dataclass(frozen=True)
class StudyPassages:
    """Every passage of every study text: its sixteen table-free measurements and its words.

    Keeping the words lets the two table-based measurements be recomputed cheaply for any word table (each
    cross-fitting fold, each "leave one kind of writing out" run) without measuring the text again.
    """

    style: list[np.ndarray]  # per text: (passages, 16)
    words: list[list[list[str]]]  # per text, per passage: its words
    lengths: list[np.ndarray]  # per text: words in each passage

    def text_words(self, i: int) -> list[str]:
        """All words of one study text."""
        return [w for passage in self.words[i] for w in passage]


def read_passages(texts: Sequence[str], idx: np.ndarray, passage_words: int, min_words: int) -> StudyPassages:
    """Cut the texts ``idx`` into passages and measure each one. Raises TextTooShortError for a text under ``min_words`` words."""
    style, words, lengths = [], [], []
    for i in idx:
        rows, tokens = [], []
        for a, b in split_into_passages(texts[i], passage_words):
            piece = texts[i][a:b]
            piece_words = tokenize_words(piece)
            if len(piece_words) < max(min_words, 1):
                raise TextTooShortError(len(piece_words), min_words)
            measured = style_features(piece, piece_words)
            rows.append([measured[n] for n in STYLE_FEATURE_NAMES])
            tokens.append(piece_words)
        style.append(np.array(rows, dtype=float))
        words.append(tokens)
        lengths.append(np.array([len(t) for t in tokens], dtype=float))
    return StudyPassages(style, words, lengths)


def learn_tables(
    passages: StudyPassages, y: np.ndarray, kinds: np.ndarray, members: np.ndarray, fold_of: np.ndarray, folds: int, min_share: float
) -> tuple[WordTables, list[WordEvidence]]:
    """The word tables for the study texts ``members``: the final ones, plus one word-evidence table per fold.

    Fold f's table is counted WITHOUT the texts of fold f. Measuring a text with a table that counted its own words
    under its own label would let the label leak into the measurement (the model would look better than it is).
    ``fold_of`` holds the fold of each member, in the same order as ``members``.
    """
    words = [passages.text_words(i) for i in members]
    labels = y[members]
    by_kind: dict[str, list[list[str]]] = {}
    for tokens, kind in zip(words, kinds[members], strict=True):
        by_kind.setdefault(str(kind), []).append(tokens)
    vocabulary = common_vocabulary(by_kind, min_share)  # only words common to EVERY kind: style, not topic
    if not vocabulary:
        raise ValueError("No word is common to every kind of writing; the corpus is too small or too uneven.")

    def table(keep: np.ndarray) -> WordEvidence:
        """Counts the everyday words of the kept texts, human and AI separately."""
        human = (w for w, label, k in zip(words, labels, keep, strict=True) if k and label == 0)
        ai = (w for w, label, k in zip(words, labels, keep, strict=True) if k and label == 1)
        return WordEvidence.fit(human, ai, vocabulary)

    everything = np.ones(len(members), dtype=bool)
    tables = WordTables(WordModel.fit(words), table(everything))
    return tables, [table(fold_of != f) for f in range(folds)]


def measure(passages: StudyPassages, i: int, frequency: WordModel, evidence: WordEvidence) -> np.ndarray:
    """All eighteen measurements for every passage of study text ``i``, with the given word tables."""
    out = np.empty((len(passages.style[i]), len(FEATURE_NAMES)))
    out[:, _STYLE_COLUMNS] = passages.style[i]
    out[:, _TABLE_COLUMNS] = [[frequency.surprisal(words), evidence.evidence(words)] for words in passages.words[i]]
    return out


def one_passage_per_text(matrices: list[np.ndarray], lengths: list[np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One random passage per study text: every text counts once, and the rows are independent of each other.

    STATS: independent observations. Hypothesis tests assume independence; many passages from one text are not independent.
    """
    picks = [int(rng.integers(len(m))) for m in matrices]
    x = np.array([m[k] for m, k in zip(matrices, picks, strict=True)])
    wc = np.array([ln[k] for ln, k in zip(lengths, picks, strict=True)])
    return x, wc


def passage_training_set(
    matrices: list[np.ndarray], y: np.ndarray, texts: np.ndarray, kinds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All passages of the given study texts, with their text's label and a weight for each passage.

    The weights do two things. Inside a text, its passages share one unit of weight, so a long text counts no more than a
    short one. Across the corpus, every cell (kind of writing x human/AI) gets the same total weight, so the largest
    dataset cannot dominate what is learned and a small group is not ignored (post-stratification weights).
    """
    x = np.vstack([matrices[i] for i in texts])
    counts = np.array([len(matrices[i]) for i in texts])
    labels = np.repeat(y[texts], counts)
    weights = np.repeat(1.0 / counts, counts)
    cells = np.repeat([f"{kind}|{label}" for kind, label in zip(kinds[texts], y[texts], strict=True)], counts)
    for cell in np.unique(cells):
        weights[cells == cell] /= weights[cells == cell].sum()
    return x, labels, weights * len(weights) / weights.sum()  # rescaled to average 1, the scale the tree learner expects
