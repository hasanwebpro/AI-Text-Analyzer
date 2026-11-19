"""Step 2 of the method: turn one passage of text into eighteen numbers.

All functions here are pure (no I/O), so they can be unit-tested against hand-counted examples.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from statistics import stdev

from app.stats.word_tables import WordTables

FEATURE_NAMES: tuple[str, ...] = (
    "avg_sentence_length",
    "sentence_length_sd",
    "avg_word_length",
    "vocabulary_variety",
    "punctuation_per_100_words",
    "word_surprisal",
    # Style features. ChatGPT-style writing tends to avoid contractions and the first person, lean on formal connectives, and keep
    # a tidy structure; people type informally. None of them is a rule on its own, together they are strong evidence.
    "contractions",
    "first_person",
    "second_person",
    "formal_connectives",
    "questions_exclamations",
    "commas",
    "lowercase_starts",
    # Habits that point the same way in every kind of writing we studied: people cite figures, use acronyms, chain clauses
    # with semicolons and typed dashes, and open sentences with And, But or So. Generated prose is smoother and more generic.
    "semicolons_dashes",
    "numbers",
    "capital_words",
    "conjunction_starts",
    # Bayes on everyday words: is the wording more typical of the AI texts or of the human ones? (see word_evidence.py)
    "word_evidence",
)
# The two measurements that need a word table learned from the study texts; the other sixteen need only the passage itself.
TABLE_FEATURE_NAMES: tuple[str, ...] = ("word_surprisal", "word_evidence")
STYLE_FEATURE_NAMES: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if n not in TABLE_FEATURE_NAMES)

DEFAULT_MIN_WORDS = 20
MATTR_WINDOW = 20

# A "word" is a run of letters/digits, optionally with internal apostrophes ("it's").
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# A sentence ends at . ! ? followed by whitespace (decimals like 3.14 have no space, so they survive), or at the structure of
# the document: a blank line, or the line break before a bullet ("- ", "* ", a bullet dot, "1." or "1)") or a "#" heading.
# A line break in the middle of a paragraph is NOT a boundary, because PDF text wraps lines wherever the page does.
# Known limit: abbreviations such as "Dr. Smith" are over-split; accepted for a transparent method.
_SENTENCE_BREAK_RE = re.compile(
    r"(?<=[.!?])\s+"
    r"|\n(?:[ \t]*\n)+"
    r"|\n(?=[ \t]*(?:[-*\u2022\u2013]\s|\d{1,2}[.)]\s|#{1,6}\s))"
)
# A bare list number such as "1." or "12." (what is left of a span when it is only a list marker).
_LIST_NUMBER_RE = re.compile(r"[ \t]*\d{1,2}\.")
# A "prose" sentence ends with real sentence punctuation. Headings, bullet items and labels do not; they are fragments.
_PROSE_END_RE = re.compile(r"[.!?\u2026:][\"'\u201d\u2019)\]*]*\s*$")
# Em and en dashes are left out of every count on purpose. In the 2022 study texts people used them more than ChatGPT did, but
# newer models are known for using them heavily, so a rule learned from them would point the wrong way today.
_PUNCTUATION_RE = re.compile(r"[,.;:!?()\"“”\-…]")
# A figure in the text: 2019, 3.5, 1,200, 40 (the % sign is not part of it).
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# The number of a list item at the start of a line ("1." or "2)"): structure, not a figure.
_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*\d{1,2}[.)](?=\s)")
_CAPITAL_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
_OPENING_CONJUNCTIONS = frozenset({"and", "but", "so", "or"})


_CONTRACTION_RE = re.compile(r"\b\w+(?:n't|'re|'ve|'ll|'d|'m|'s)\b", re.IGNORECASE)
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself"})
_CONNECTIVE_WORDS = frozenset({
    "however", "furthermore", "moreover", "additionally", "therefore", "thus", "consequently", "ultimately", "overall", "importantly",
    "significantly", "essentially", "generally", "typically", "notably", "specifically", "particularly", "crucial", "essential", "various", "numerous",
})
_CONNECTIVE_PHRASES = (
    "in conclusion", "it is important", "it's important", "in addition", "as a result", "on the other hand", "plays a crucial role",
    "a variety of", "a range of", "there are several", "it is essential", "can be used", "it is worth", "keep in mind", "in summary",
)


class TextTooShortError(ValueError):
    """Raised when a text has too few words for its statistics to mean anything."""

    def __init__(self, word_count: int, min_words: int) -> None:
        super().__init__(f"Text has {word_count} words; at least {min_words} are needed.")
        self.word_count = word_count
        self.min_words = min_words


def _normalise(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'")


def tokenize_words(text: str) -> list[str]:
    """Lower-cased words with punctuation removed."""
    return _WORD_RE.findall(_normalise(text).lower())


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) character offsets of each sentence, with surrounding whitespace excluded."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        if _LIST_NUMBER_RE.fullmatch(text[start : match.start()]):
            continue  # the "1." in "1. First item" is a list marker, not the end of a sentence
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))

    trimmed = []
    for a, b in spans:
        segment = text[a:b]
        lead = len(segment) - len(segment.lstrip())
        trail = len(segment) - len(segment.rstrip())
        if a + lead < b - trail:
            trimmed.append((a + lead, b - trail))
    return trimmed


def split_sentences(text: str) -> list[str]:
    """Split on terminal punctuation; text with no terminator counts as one sentence."""
    return [text[a:b] for a, b in sentence_spans(text)]


def _prose_lengths(text: str) -> list[int]:
    """Word counts of the real sentences. Headings and bullet items (fragments) are left out so a list cannot distort
    sentence length; if a text has no real sentence at all, every line counts."""
    prose, every = [], []
    for a, b in sentence_spans(text):
        n = len(tokenize_words(text[a:b]))
        if n == 0:
            continue  # a divider such as "---"
        every.append(n)
        if _PROSE_END_RE.search(text[a:b]):
            prose.append(n)
    return prose or every


def _lowercase_start_share(text: str) -> float:
    """Share of sentences whose first letter is lower-case (informal typing; 0 for tidy prose)."""
    starts = []
    for a, b in sentence_spans(text):
        letters = [ch for ch in text[a:b] if ch.isalpha()]
        if letters:
            starts.append(letters[0].islower())
    return sum(starts) / len(starts) if starts else 0.0


def _conjunction_start_share(text: str) -> float:
    """Share of sentences that open with And, But, So or Or (in any capitalisation)."""
    opens = []
    for a, b in sentence_spans(text):
        words = tokenize_words(text[a:b])
        if words:
            opens.append(words[0] in _OPENING_CONJUNCTIONS)
    return sum(opens) / len(opens) if opens else 0.0


def count_sentences(text: str) -> int:
    """How many sentences the text has (real sentences only, unless it is nothing but fragments)."""
    return len(_prose_lengths(text))


def moving_average_ttr(words: Sequence[str], window: int = MATTR_WINDOW) -> float:
    """Vocabulary variety (unique / total) averaged over every ``window``-word stretch (MATTR).

    Plain unique/total falls as a text gets longer, so it partly measures length. Measuring it in
    fixed-size stretches removes that dependence. Lists no longer than the window use the plain ratio.
    """
    n = len(words)
    if n <= window:
        return len(set(words)) / n
    uniques = [len(set(words[i : i + window])) for i in range(n - window + 1)]
    return sum(uniques) / len(uniques) / window


def style_features(text: str, words: Sequence[str]) -> dict[str, float]:
    """The sixteen measurements that need nothing but the passage itself (``words`` = ``tokenize_words(text)``)."""
    sentence_lengths = _prose_lengths(text)
    n_words = len(words)
    per_100 = 100.0 / n_words
    normalised = _normalise(text)
    lowered = normalised.lower()
    return {
        "avg_sentence_length": sum(sentence_lengths) / len(sentence_lengths),
        # Variation in sentence length ("burstiness"). One sentence shows no variation, so 0 rather than undefined.
        "sentence_length_sd": stdev(sentence_lengths) if len(sentence_lengths) > 1 else 0.0,
        "avg_word_length": sum(len(w.replace("'", "")) for w in words) / n_words,
        "vocabulary_variety": moving_average_ttr(words),
        "punctuation_per_100_words": len(_PUNCTUATION_RE.findall(text)) * per_100,
        "contractions": len(_CONTRACTION_RE.findall(normalised)) * per_100,
        "first_person": sum(w in _FIRST_PERSON for w in words) * per_100,
        "second_person": sum(w in _SECOND_PERSON for w in words) * per_100,
        "formal_connectives": (sum(w in _CONNECTIVE_WORDS for w in words) + sum(lowered.count(p) for p in _CONNECTIVE_PHRASES)) * per_100,
        "questions_exclamations": (text.count("?") + text.count("!")) * per_100,
        "commas": text.count(",") * per_100,
        "lowercase_starts": _lowercase_start_share(text),
        "semicolons_dashes": (text.count(";") + text.count(" - ")) * per_100,
        "numbers": len(_NUMBER_RE.findall(_LIST_MARKER_RE.sub("", text))) * per_100,
        "capital_words": len(_CAPITAL_WORD_RE.findall(text)) * per_100,
        "conjunction_starts": _conjunction_start_share(text),
    }


def extract_features(text: str, tables: WordTables, min_words: int = DEFAULT_MIN_WORDS) -> dict[str, float]:
    """Compute the eighteen features for one passage, in the order of ``FEATURE_NAMES``.

    Raises:
        TextTooShortError: fewer than ``min_words`` words (a mean over a handful of words is noise).
    """
    words = tokenize_words(text)
    if len(words) < max(min_words, 1):
        raise TextTooShortError(len(words), min_words)
    features = style_features(text, words)
    features["word_surprisal"] = tables.frequency.surprisal(words)
    features["word_evidence"] = tables.evidence.evidence(words)
    return {name: features[name] for name in FEATURE_NAMES}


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
