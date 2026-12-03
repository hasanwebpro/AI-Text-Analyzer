"""Basic text processing: words and sentences. Everything else in the project builds on these two ideas.

ML STEP: preprocessing of one text (tokenisation), before any measurement.

SOLID: Single Responsibility. Only cutting text into words and sentences; no measuring, no statistics.
"""

from __future__ import annotations

import re

# A "word" is a run of letters/digits, optionally with internal apostrophes ("it's").
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# A sentence ends at . ! ? followed by whitespace (decimals like 3.14 have no space, so they survive), or at the structure of
# the document: a blank line, or the line break before a bullet ("- ", "* ", a bullet dot, "1." or "1)") or a "#" heading.
# A line break in the middle of a paragraph is NOT a boundary, because PDF text wraps lines wherever the page does.
# Known limit: abbreviations such as "Dr. Smith" are over-split; accepted for a transparent method.
_SENTENCE_BREAK_RE = re.compile(
    r"(?<=[.!?])\s+"
    r"|\n(?:[ \t]*\n)+"
    r"|\n(?=[ \t]*(?:[-*•–]\s|\d{1,2}[.)]\s|#{1,6}\s))"
)
# A bare list number such as "1." or "12." (what is left of a span when it is only a list marker).
_LIST_NUMBER_RE = re.compile(r"[ \t]*\d{1,2}\.")
# A "prose" sentence ends with real sentence punctuation. Headings, bullet items and labels do not; they are fragments.
_PROSE_END_RE = re.compile(r"[.!?…:][\"'”’)\]*]*\s*$")


def normalise_apostrophes(text: str) -> str:
    """Curly apostrophes become straight ones, so "it’s" and "it's" count the same."""
    return text.replace("’", "'").replace("‘", "'")


def tokenize_words(text: str) -> list[str]:
    """Lower-cased words with punctuation removed."""
    return _WORD_RE.findall(normalise_apostrophes(text).lower())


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


def prose_sentence_lengths(text: str) -> list[int]:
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


def count_sentences(text: str) -> int:
    """How many sentences the text has (real sentences only, unless it is nothing but fragments)."""
    return len(prose_sentence_lengths(text))
