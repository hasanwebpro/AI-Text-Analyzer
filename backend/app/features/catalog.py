"""The 18 features: THE one list that names each measurement, explains it, and says which function computes it.

SOLID: Open/Closed. To add a feature, write its function in measures.py and add one entry here; the rest of the
program (training, scoring, the API and the web page) reads this list. (The model must then be retrained.)

The order of ``FEATURES`` is the order of the numbers the model was trained on: do not reorder it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from app.features import measures as m


@dataclass(frozen=True)
class Feature:
    """One measurement: its names, unit, formula, why it matters and the function that computes it."""
    name: str  # key used in code and in model.json
    label: str  # what people see
    unit: str
    formula: str  # shown in the app so anyone can check the arithmetic
    idea: str  # why it might separate human and AI writing
    measure: Callable[..., float]  # (Passage) -> float, or (Passage, WordTables) -> float
    needs_word_tables: bool = False  # True when the measurement uses probabilities learned from the study texts


FEATURES: tuple[Feature, ...] = (
    Feature("avg_sentence_length", "Sentence length", "words per sentence", "words / sentences",
            "How long the typical sentence runs. Generated text tends to keep sentences a moderate, even size.",
            m.average_sentence_length),
    Feature("sentence_length_sd", "Sentence rhythm", "SD of words per sentence", "standard deviation of the sentence lengths",
            "How much sentence length varies. Writers mix short and long sentences; steadier rhythm can signal a model.",
            m.sentence_length_sd),
    Feature("avg_word_length", "Word length", "letters per word", "letters / words",
            "Formal, abstract vocabulary uses longer words than everyday speech does.",
            m.average_word_length),
    Feature("vocabulary_variety", "Vocabulary variety", "unique / total words",
            "unique words / total words, averaged over every 20-word stretch",
            "Closer to 1 means few repeated words. Measuring it in fixed 20-word stretches stops it from simply falling as texts get longer.",
            m.vocabulary_variety),
    Feature("punctuation_per_100_words", "Punctuation", "marks per 100 words", "punctuation marks / words x 100",
            "Commas, colons, brackets and hyphens show how a writer structures a thought.",
            m.punctuation_per_100_words),
    Feature("word_surprisal", "Word surprise", "bits per word", "average of -log2 P(word), with P taken from the study texts",
            "A probability-based measure of how predictable the wording is. Rarer words carry more bits of surprise.",
            m.word_surprisal, needs_word_tables=True),
    Feature("contractions", "Contractions", "per 100 words", "contractions (don't, it's, we'll...) / words x 100",
            "People contract words as they type; ChatGPT-style writing usually spells them out.",
            m.contractions),
    Feature("first_person", "First person", "per 100 words", "I, me, my, we, our... / words x 100",
            "Personal accounts use I and we; generated answers tend to stay impersonal.",
            m.first_person),
    Feature("second_person", "Addressing the reader", "per 100 words", "you, your... / words x 100",
            "Advice-style answers speak to \"you\"; the rate differs between writers and kinds of writing.",
            m.second_person),
    Feature("formal_connectives", "Formal connectives", "per 100 words", "however, furthermore, in conclusion, it is important... / words x 100",
            "Generated text leans on formal linking words and stock phrases more than people do.",
            m.formal_connectives),
    Feature("questions_exclamations", "Questions and exclamations", "per 100 words", "? and ! / words x 100",
            "People ask and exclaim; neutral generated prose rarely does.",
            m.questions_exclamations),
    Feature("commas", "Commas", "per 100 words", "commas / words x 100",
            "How a writer chains clauses; separate from the other punctuation.",
            m.commas),
    Feature("lowercase_starts", "Lower-case sentence starts", "share of sentences", "sentences starting with a small letter / sentences",
            "A sign of casual typing; tidy generated text almost never does it.",
            m.lowercase_starts),
    Feature("semicolons_dashes", "Semicolons and typed dashes", "per 100 words", "semicolons and spaced hyphens ( - ) / words x 100",
            "People chain thoughts with a semicolon or a quick \" - \". Em dashes are left out on purpose: newer AI models use them "
            "heavily, so the old pattern would mislead.",
            m.semicolons_dashes),
    Feature("numbers", "Figures", "per 100 words", "numbers written in digits / words x 100 (list numbering excluded)",
            "People cite specifics: years, amounts, measurements. Generated explanations stay general.",
            m.numbers),
    Feature("capital_words", "Words in capitals", "per 100 words", "words of two or more capital letters / words x 100",
            "Acronyms such as IRS or DNA, and the occasional shouted word. Both are more common in what people write.",
            m.capital_words),
    Feature("conjunction_starts", "Sentences opening with And, But, So", "share of sentences", "sentences that start with and, but, so or or / sentences",
            "A habit of speech that carries over into typing; edited and generated prose avoids it.",
            m.conjunction_starts),
    Feature("word_evidence", "Everyday-word evidence", "log-odds per word", "average of ln[ P(word | AI) / P(word | human) ] over the passage's words",
            "Bayes on everyday words. Each common word is a little more typical of one group; averaged over a passage, "
            "positive means the wording leans AI, negative means it leans human.",
            m.word_evidence, needs_word_tables=True),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
TABLE_FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES if f.needs_word_tables)
STYLE_FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES if not f.needs_word_tables)

# The measurements in five families, so the page can show them in groups instead of one long list.
FEATURE_FAMILIES: tuple[dict[str, object], ...] = (
    {"key": "shape", "label": "Sentence shape", "features": ("avg_sentence_length", "sentence_length_sd")},
    {"key": "words", "label": "Word choice", "features": ("word_evidence", "word_surprisal", "avg_word_length", "vocabulary_variety", "formal_connectives")},
    {"key": "specifics", "label": "Specifics", "features": ("numbers", "capital_words")},
    {"key": "voice", "label": "Voice",
     "features": ("contractions", "first_person", "second_person", "questions_exclamations", "lowercase_starts", "conjunction_starts")},
    {"key": "punctuation", "label": "Punctuation", "features": ("punctuation_per_100_words", "commas", "semicolons_dashes")},
)
_FAMILY_OF = {name: family["key"] for family in FEATURE_FAMILIES for name in family["features"]}  # type: ignore[union-attr]
# Plain dictionaries for the API (descriptions only, no functions).
FEATURE_INFO: tuple[dict[str, str], ...] = tuple(
    {"name": f.name, "label": f.label, "unit": f.unit, "formula": f.formula, "idea": f.idea, "family": _FAMILY_OF[f.name]} for f in FEATURES
)
