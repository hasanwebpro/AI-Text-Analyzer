"""Plain-language descriptions of the features, shown next to the numbers in the web app."""

from __future__ import annotations

FEATURE_INFO: tuple[dict[str, str], ...] = (
    {
        "name": "avg_sentence_length",
        "label": "Sentence length",
        "unit": "words per sentence",
        "formula": "words / sentences",
        "idea": "How long the typical sentence runs. Generated text tends to keep sentences a moderate, even size.",
    },
    {
        "name": "sentence_length_sd",
        "label": "Sentence rhythm",
        "unit": "SD of words per sentence",
        "formula": "standard deviation of the sentence lengths",
        "idea": "How much sentence length varies. Writers mix short and long sentences; steadier rhythm can signal a model.",
    },
    {
        "name": "avg_word_length",
        "label": "Word length",
        "unit": "letters per word",
        "formula": "letters / words",
        "idea": "Formal, abstract vocabulary uses longer words than everyday speech does.",
    },
    {
        "name": "vocabulary_variety",
        "label": "Vocabulary variety",
        "unit": "unique / total words",
        "formula": "unique words / total words, averaged over every 20-word stretch",
        "idea": "Closer to 1 means few repeated words. Measuring it in fixed 20-word stretches stops it from simply falling as texts get longer.",
    },
    {
        "name": "punctuation_per_100_words",
        "label": "Punctuation",
        "unit": "marks per 100 words",
        "formula": "punctuation marks / words x 100",
        "idea": "Commas, colons, brackets and hyphens show how a writer structures a thought.",
    },
    {
        "name": "word_surprisal",
        "label": "Word surprise",
        "unit": "bits per word",
        "formula": "average of -log2 P(word), with P taken from the study texts",
        "idea": "A probability-based measure of how predictable the wording is. Rarer words carry more bits of surprise.",
    },
    {"name": "contractions", "label": "Contractions", "unit": "per 100 words", "formula": "contractions (don't, it's, we'll...) / words x 100",
     "idea": "People contract words as they type; ChatGPT-style writing usually spells them out."},
    {"name": "first_person", "label": "First person", "unit": "per 100 words", "formula": "I, me, my, we, our... / words x 100",
     "idea": "Personal accounts use I and we; generated answers tend to stay impersonal."},
    {"name": "second_person", "label": "Addressing the reader", "unit": "per 100 words", "formula": "you, your... / words x 100",
     "idea": "Advice-style answers speak to \"you\"; the rate differs between writers and kinds of writing."},
    {"name": "formal_connectives", "label": "Formal connectives", "unit": "per 100 words",
     "formula": "however, furthermore, in conclusion, it is important... / words x 100",
     "idea": "Generated text leans on formal linking words and stock phrases more than people do."},
    {"name": "questions_exclamations", "label": "Questions and exclamations", "unit": "per 100 words", "formula": "? and ! / words x 100",
     "idea": "People ask and exclaim; neutral generated prose rarely does."},
    {"name": "commas", "label": "Commas", "unit": "per 100 words", "formula": "commas / words x 100",
     "idea": "How a writer chains clauses; separate from the other punctuation."},
    {"name": "lowercase_starts", "label": "Lower-case sentence starts", "unit": "share of sentences",
     "formula": "sentences starting with a small letter / sentences",
     "idea": "A sign of casual typing; tidy generated text almost never does it."},
    {"name": "semicolons_dashes", "label": "Semicolons and typed dashes", "unit": "per 100 words",
     "formula": "semicolons and spaced hyphens ( - ) / words x 100",
     "idea": "People chain thoughts with a semicolon or a quick \" - \". Em dashes are left out on purpose: newer AI models use them "
             "heavily, so the old pattern would mislead."},
    {"name": "numbers", "label": "Figures", "unit": "per 100 words", "formula": "numbers written in digits / words x 100 (list numbering excluded)",
     "idea": "People cite specifics: years, amounts, measurements. Generated explanations stay general."},
    {"name": "capital_words", "label": "Words in capitals", "unit": "per 100 words", "formula": "words of two or more capital letters / words x 100",
     "idea": "Acronyms such as IRS or DNA, and the occasional shouted word. Both are more common in what people write."},
    {"name": "conjunction_starts", "label": "Sentences opening with And, But, So", "unit": "share of sentences",
     "formula": "sentences that start with and, but, so or or / sentences",
     "idea": "A habit of speech that carries over into typing; edited and generated prose avoids it."},
    {"name": "word_evidence", "label": "Everyday-word evidence", "unit": "log-odds per word",
     "formula": "average of ln[ P(word | AI) / P(word | human) ] over the passage's words",
     "idea": "Bayes on everyday words. Each common word is a little more typical of one group; averaged over a passage, "
             "positive means the wording leans AI, negative means it leans human."},
)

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
FEATURE_INFO = tuple({**info, "family": _FAMILY_OF[info["name"]]} for info in FEATURE_INFO)
