"""ML STEP: feature engineering. Turn one passage of text into the 18 numbers the model reads.

The pieces:
    text_tools.py   words and sentences
    measures.py     one function per measurement
    catalog.py      the list of features (name, label, formula, function)
    this file       build the numbers for one passage

All functions here are pure (no I/O), so they can be unit-tested against hand-counted examples.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.features.catalog import FEATURE_NAMES, FEATURES, STYLE_FEATURE_NAMES, TABLE_FEATURE_NAMES
from app.features.measures import MATTR_WINDOW, Passage, moving_average_ttr
from app.features.text_tools import count_sentences, sentence_spans, split_sentences, tokenize_words
from app.features.word_tables import WordTables

DEFAULT_MIN_WORDS = 20


class TextTooShortError(ValueError):
    """Raised when a text has too few words for its statistics to mean anything."""

    def __init__(self, word_count: int, min_words: int) -> None:
        super().__init__(f"Text has {word_count} words; at least {min_words} are needed.")
        self.word_count = word_count
        self.min_words = min_words


def style_features(text: str, words: Sequence[str]) -> dict[str, float]:
    """The sixteen measurements that need nothing but the passage itself (``words`` = ``tokenize_words(text)``)."""
    passage = Passage(text, words)
    return {f.name: f.measure(passage) for f in FEATURES if not f.needs_word_tables}


def extract_features(text: str, tables: WordTables, min_words: int = DEFAULT_MIN_WORDS) -> dict[str, float]:
    """Compute all eighteen features for one passage, in the order of ``FEATURE_NAMES``.

    Raises:
        TextTooShortError: fewer than ``min_words`` words (a mean over a handful of words is noise).
    """
    words = tokenize_words(text)
    if len(words) < max(min_words, 1):
        raise TextTooShortError(len(words), min_words)
    passage = Passage(text, words)
    return {f.name: f.measure(passage, tables) if f.needs_word_tables else f.measure(passage) for f in FEATURES}


__all__ = [
    "DEFAULT_MIN_WORDS",
    "FEATURE_NAMES",
    "MATTR_WINDOW",
    "STYLE_FEATURE_NAMES",
    "TABLE_FEATURE_NAMES",
    "TextTooShortError",
    "count_sentences",
    "extract_features",
    "moving_average_ttr",
    "sentence_spans",
    "split_sentences",
    "style_features",
    "tokenize_words",
]
