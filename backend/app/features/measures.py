"""ML STEP: feature engineering. One small function per measurement: a passage of text goes in, one number comes out.

STATS: most measurements are rates (per 100 words) or means; vocabulary variety is a moving average; word surprise is
information theory (-log2 of a word's probability); word evidence is Bayes' theorem on common words.

SOLID: Single Responsibility. Each function measures exactly one thing. The list of features (names, labels and which
function computes each) lives in catalog.py.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from statistics import stdev

from app.features.text_tools import normalise_apostrophes, prose_sentence_lengths, sentence_spans, tokenize_words
from app.features.word_tables import WordTables

MATTR_WINDOW = 20

# Em and en dashes are left out of every count on purpose. In the 2022 study texts people used them more than ChatGPT did, but
# newer models are known for using them heavily, so a rule learned from them would point the wrong way today.
_PUNCTUATION_RE = re.compile(r"[,.;:!?()\"“”\-…]")
# A figure in the text: 2019, 3.5, 1,200, 40 (the % sign is not part of it).
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# The number of a list item at the start of a line ("1." or "2)"): structure, not a figure.
_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*\d{1,2}[.)](?=\s)")
_CAPITAL_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
_CONTRACTION_RE = re.compile(r"\b\w+(?:n't|'re|'ve|'ll|'d|'m|'s)\b", re.IGNORECASE)
_OPENING_CONJUNCTIONS = frozenset({"and", "but", "so", "or"})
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


@dataclass(frozen=True)
class Passage:
    """One passage prepared once, so each measurement does not repeat the same work."""

    text: str
    words: Sequence[str]  # tokenize_words(text)

    @cached_property
    def per_100_words(self) -> float:
        """Multiply a count by this to get a rate per 100 words."""
        return 100.0 / len(self.words)

    @cached_property
    def sentence_lengths(self) -> list[int]:
        """Words in each real sentence (headings and list items are left out)."""
        return prose_sentence_lengths(self.text)

    @cached_property
    def normalised(self) -> str:
        """The text with curly apostrophes made straight."""
        return normalise_apostrophes(self.text)


# ------------------------------------------------------------------------------------------------ sentence shape
def average_sentence_length(p: Passage) -> float:
    """STATS: mean number of words per sentence."""
    return sum(p.sentence_lengths) / len(p.sentence_lengths)


def sentence_length_sd(p: Passage) -> float:
    """Variation in sentence length ("burstiness"). One sentence shows no variation, so 0 rather than undefined."""
    return stdev(p.sentence_lengths) if len(p.sentence_lengths) > 1 else 0.0


# ------------------------------------------------------------------------------------------------ word choice
def average_word_length(p: Passage) -> float:
    """STATS: mean letters per word (apostrophes not counted)."""
    return sum(len(w.replace("'", "")) for w in p.words) / len(p.words)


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


def vocabulary_variety(p: Passage) -> float:
    """STATS: unique / total words, averaged over every 20-word stretch so length does not change it."""
    return moving_average_ttr(p.words)


def formal_connectives(p: Passage) -> float:
    """"however", "in conclusion", "it is important"... per 100 words."""
    lowered = p.normalised.lower()
    hits = sum(w in _CONNECTIVE_WORDS for w in p.words) + sum(lowered.count(phrase) for phrase in _CONNECTIVE_PHRASES)
    return hits * p.per_100_words


def word_surprisal(p: Passage, tables: WordTables) -> float:
    """Average bits of surprise: -log2 P(word), with P estimated from the study texts."""
    return tables.frequency.surprisal(p.words)


def word_evidence(p: Passage, tables: WordTables) -> float:
    """STATS: Bayes on everyday words: the average log likelihood ratio ln P(word | AI) - ln P(word | human)."""
    return tables.evidence.evidence(p.words)


# ------------------------------------------------------------------------------------------------ specifics
def numbers(p: Passage) -> float:
    """Figures written in digits per 100 words (list numbering excluded)."""
    return len(_NUMBER_RE.findall(_LIST_MARKER_RE.sub("", p.text))) * p.per_100_words


def capital_words(p: Passage) -> float:
    """Words of two or more capitals (acronyms such as IRS) per 100 words."""
    return len(_CAPITAL_WORD_RE.findall(p.text)) * p.per_100_words


# ------------------------------------------------------------------------------------------------ voice
def contractions(p: Passage) -> float:
    """Words like don't or it's, per 100 words."""
    return len(_CONTRACTION_RE.findall(p.normalised)) * p.per_100_words


def first_person(p: Passage) -> float:
    """I, me, my, we, us, our and similar, per 100 words."""
    return sum(w in _FIRST_PERSON for w in p.words) * p.per_100_words


def second_person(p: Passage) -> float:
    """You, your, yours, yourself, per 100 words."""
    return sum(w in _SECOND_PERSON for w in p.words) * p.per_100_words


def questions_exclamations(p: Passage) -> float:
    """Question and exclamation marks, per 100 words."""
    return (p.text.count("?") + p.text.count("!")) * p.per_100_words


def lowercase_starts(p: Passage) -> float:
    """Share of sentences whose first letter is lower-case (informal typing; 0 for tidy prose)."""
    starts = []
    for a, b in sentence_spans(p.text):
        letters = [ch for ch in p.text[a:b] if ch.isalpha()]
        if letters:
            starts.append(letters[0].islower())
    return sum(starts) / len(starts) if starts else 0.0


def conjunction_starts(p: Passage) -> float:
    """Share of sentences that open with And, But, So or Or (in any capitalisation)."""
    opens = []
    for a, b in sentence_spans(p.text):
        words = tokenize_words(p.text[a:b])
        if words:
            opens.append(words[0] in _OPENING_CONJUNCTIONS)
    return sum(opens) / len(opens) if opens else 0.0


# ------------------------------------------------------------------------------------------------ punctuation
def punctuation_per_100_words(p: Passage) -> float:
    """Punctuation marks per 100 words (em dashes are not counted)."""
    return len(_PUNCTUATION_RE.findall(p.text)) * p.per_100_words


def commas(p: Passage) -> float:
    """Commas per 100 words."""
    return p.text.count(",") * p.per_100_words


def semicolons_dashes(p: Passage) -> float:
    """Semicolons and typed dashes (" - ") per 100 words."""
    return (p.text.count(";") + p.text.count(" - ")) * p.per_100_words
