"""Unit tests for text feature extraction (fifteen features, measured on one passage)."""

import math

import pytest

from app.features.text_features import (
    FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    TextTooShortError,
    extract_features,
    moving_average_ttr,
    split_sentences,
    style_features,
    tokenize_words,
)
from app.features.word_evidence import WordEvidence
from app.features.word_model import WordModel
from app.features.word_tables import WordTables

CORPUS = [["the", "cat", "sat", "down", "dog", "ran", "away"], ["a", "b", "c"], ["well", "yes", "no", "maybe", "really"]]


@pytest.fixture(scope="module")
def tables() -> WordTables:
    return WordTables(WordModel.fit(CORPUS), WordEvidence.fit([CORPUS[0]], [CORPUS[2]], ["the", "yes", "cat"]))


def test_tokenize_words_lowercases_and_strips_punctuation():
    assert tokenize_words("Hello, World! It's 2026.") == ["hello", "world", "it's", "2026"]


def test_split_sentences_on_terminal_punctuation():
    assert split_sentences("One two. Three four five! Six?") == ["One two.", "Three four five!", "Six?"]


def test_split_sentences_does_not_split_decimals():
    assert split_sentences("Pi is 3.14 roughly. Next.") == ["Pi is 3.14 roughly.", "Next."]


def test_split_sentences_text_without_terminator_is_one_sentence():
    assert split_sentences("no terminal punctuation here") == ["no terminal punctuation here"]


def test_the_first_six_features_are_named_in_a_fixed_order():
    assert FEATURE_NAMES[:6] == (
        "avg_sentence_length",
        "sentence_length_sd",
        "avg_word_length",
        "vocabulary_variety",
        "punctuation_per_100_words",
        "word_surprisal",
    )


def test_extract_features_known_values(tables):
    # sentences of 4 and 4 words; letters: the(3) cat(3) sat(3) down(4) the(3) dog(3) ran(3) away(4) = 26
    f = extract_features("The cat sat down. The dog ran away!", tables, min_words=1)
    assert f["avg_sentence_length"] == pytest.approx(4.0)
    assert f["sentence_length_sd"] == pytest.approx(0.0)
    assert f["avg_word_length"] == pytest.approx(26 / 8)
    assert f["vocabulary_variety"] == pytest.approx(7 / 8)  # fewer than 20 words: plain unique / total
    assert f["punctuation_per_100_words"] == pytest.approx(2 / 8 * 100)
    words = tokenize_words("The cat sat down. The dog ran away!")
    assert f["word_surprisal"] == pytest.approx(tables.frequency.surprisal(words))


def test_sentence_length_sd_measures_rhythm(tables):
    steady = extract_features("One two three. Four five six. Seven eight nine.", tables, min_words=1)
    uneven = extract_features("One. Two three four five six seven. Eight nine.", tables, min_words=1)
    assert steady["sentence_length_sd"] == pytest.approx(0.0)
    # sentence lengths 1, 6, 2 -> mean 3, sample variance (4 + 9 + 1) / 2 = 7 -> SD = sqrt(7)
    assert uneven["sentence_length_sd"] == pytest.approx(math.sqrt(7))


def test_single_sentence_has_zero_variation_not_nan(tables):
    f = extract_features("Just one sentence with several words in it.", tables, min_words=1)
    assert f["sentence_length_sd"] == 0.0


def test_moving_average_ttr_does_not_depend_on_length():
    short = ["a", "b", "c", "d", "e"] * 6  # 30 words, repeating every 5
    long = short * 10  # 300 words, same pattern
    assert moving_average_ttr(short, window=20) == pytest.approx(moving_average_ttr(long, window=20))


def test_moving_average_ttr_of_a_short_list_is_plain_ratio():
    assert moving_average_ttr(["a", "b", "a", "b"], window=20) == pytest.approx(0.5)


def test_moving_average_ttr_known_value():
    words = ["a", "a", "b", "b", "c", "c"]
    # windows of 4: [a a b b]=2, [a b b c]=3, [b b c c]=2 -> mean unique 7/3, divided by 4
    assert moving_average_ttr(words, window=4) == pytest.approx((2 + 3 + 2) / 3 / 4)


def test_punctuation_counts_marks_per_100_words(tables):
    f = extract_features("Well, yes; no: maybe. Really? Yes!", tables, min_words=1)
    assert f["punctuation_per_100_words"] == pytest.approx(6 / 6 * 100)


def test_extract_features_rejects_text_below_minimum_words(tables):
    with pytest.raises(TextTooShortError) as exc:
        extract_features("Too short.", tables, min_words=10)
    assert (exc.value.word_count, exc.value.min_words) == (2, 10)


def test_extract_features_rejects_blank_text(tables):
    with pytest.raises(TextTooShortError):
        extract_features("   \n\t ", tables, min_words=1)


def test_features_are_finite_numbers(tables):
    f = extract_features("This is a normal sentence with enough words in it. And another one follows here.", tables, min_words=5)
    assert all(math.isfinite(v) for v in f.values())


# ---------------------------------------------------------------- structured text: headings, bullets, paragraphs (ChatGPT output, Word and PDF text)
from app.features.text_features import count_sentences, sentence_spans  # noqa: E402


def _pieces(text):
    return [text[a:b] for a, b in sentence_spans(text)]


def test_a_blank_line_ends_a_sentence_even_without_a_full_stop():
    text = "**Main Causes**\n\nBurning fuels releases gas. Forests absorb it."
    assert _pieces(text) == ["**Main Causes**", "Burning fuels releases gas.", "Forests absorb it."]


def test_every_bullet_is_its_own_unit():
    text = "Key effects:\n- Rising global temperatures\n- Melting ice caps\n* Stronger storms\n1. Lost habitats\n2) Higher seas"
    assert _pieces(text) == ["Key effects:", "- Rising global temperatures", "- Melting ice caps", "* Stronger storms", "1. Lost habitats", "2) Higher seas"]


def test_a_sentence_wrapped_across_lines_is_still_one_sentence():
    # PDF text breaks lines wherever the page does; that must not split a sentence
    assert _pieces("This sentence is wrapped\nacross two lines. And then another one.") == [
        "This sentence is wrapped\nacross two lines.",
        "And then another one.",
    ]


def test_fragments_do_not_distort_the_sentence_statistics(tables):
    prose = "One two three four five six. Seven eight nine ten eleven twelve."
    with_list = prose + "\n\n- item a b\n- item c d\n- item e"
    plain, listed = extract_features(prose, tables, min_words=1), extract_features(with_list, tables, min_words=1)
    assert listed["avg_sentence_length"] == pytest.approx(plain["avg_sentence_length"]) == pytest.approx(6.0)
    assert listed["sentence_length_sd"] == pytest.approx(0.0)


def test_list_words_still_count_for_the_other_measurements(tables):
    prose = "One two three four five six."
    listed = extract_features(prose + "\n\n- a\n- b", tables, min_words=1)
    assert listed["avg_word_length"] < extract_features(prose, tables, min_words=1)["avg_word_length"]  # the one-letter items count


def test_a_text_made_only_of_fragments_falls_back_to_counting_each_line(tables):
    f = extract_features("- first item here\n- second item here now\n- third", tables, min_words=1)
    assert f["avg_sentence_length"] == pytest.approx((3 + 4 + 1) / 3)


def test_dividers_with_no_words_are_ignored(tables):
    f = extract_features("One two three four.\n\n---\n\nFive six seven eight.", tables, min_words=1)
    assert f["avg_sentence_length"] == pytest.approx(4.0)


def test_count_sentences_counts_prose_sentences_not_bullets():
    assert count_sentences("Intro sentence here. Another one.\n\n- bullet a\n- bullet b") == 2
    assert count_sentences("- only\n- bullets") == 2  # nothing else to count


# ---------------------------------------------------------------- style features that separate ChatGPT-style writing from people's
def _f(text, tables):
    return extract_features(text, tables, min_words=1)


def test_the_style_and_word_features_are_named_in_a_fixed_order():
    assert FEATURE_NAMES[6:13] == (
        "contractions",
        "first_person",
        "second_person",
        "formal_connectives",
        "questions_exclamations",
        "commas",
        "lowercase_starts",
    )
    assert FEATURE_NAMES[13:] == ("semicolons_dashes", "numbers", "capital_words", "conjunction_starts", "word_evidence")
    assert len(FEATURE_NAMES) == 18


def test_contractions_are_counted_per_100_words(tables):
    f = _f("I don't think it's right, but we'll see what they've done.", tables)  # 11 words, 4 contractions
    assert f["contractions"] == pytest.approx(4 / 11 * 100)
    assert _f("I do not think it is right.", tables)["contractions"] == 0.0


def test_curly_apostrophes_count_as_contractions(tables):
    assert _f("It’s fine and we don’t mind at all.", tables)["contractions"] == pytest.approx(2 / 8 * 100)


def test_first_and_second_person_words_are_counted(tables):
    f = _f("I told you that my friend and we could help your team.", tables)  # 12 words: I, my, we | you, your
    assert f["first_person"] == pytest.approx(3 / 12 * 100)
    assert f["second_person"] == pytest.approx(2 / 12 * 100)


def test_formal_connectives_include_single_words_and_phrases(tables):
    f = _f("However, it is important to note this. Furthermore, in conclusion we agree.", tables)  # 12 words
    # however, furthermore + "it is important" + "in conclusion"
    assert f["formal_connectives"] == pytest.approx(4 / 12 * 100)


def test_questions_and_exclamations_per_100_words(tables):
    f = _f("Why is that so? Wow! Really? Yes.", tables)  # 7 words
    assert f["questions_exclamations"] == pytest.approx(3 / 7 * 100)


def test_commas_are_counted_on_their_own(tables):
    assert _f("One, two, three and four.", tables)["commas"] == pytest.approx(2 / 5 * 100)


def test_lowercase_sentence_starts_measure_informal_typing(tables):
    assert _f("this starts low. And this does not. also low.", tables)["lowercase_starts"] == pytest.approx(2 / 3)
    assert _f("All proper here. Every sentence too.", tables)["lowercase_starts"] == 0.0


def test_semicolons_and_typed_dashes_are_counted_but_colons_and_em_dashes_are_not(tables):
    f = _f("Note: this works; really — it does - truly; yes.", tables)  # 8 words: two semicolons and one spaced hyphen
    assert f["semicolons_dashes"] == pytest.approx(3 / 8 * 100)
    assert _f("A well-known fact: it works.", tables)["semicolons_dashes"] == 0.0  # a hyphen inside a word is not a dash


def test_numbers_are_counted_once_each_and_list_markers_are_not_numbers(tables):
    f = _f("In 2019 it cost 3.5 million, about 1,200 a day or 40%.", tables)  # 12 words by the tokenizer; four numbers
    assert f["numbers"] == pytest.approx(4 / len(tokenize_words("In 2019 it cost 3.5 million, about 1,200 a day or 40%.")) * 100)
    listed = "Three reasons follow.\n1. Cost is low.\n2. Speed is high.\n3) It works."
    assert _f(listed, tables)["numbers"] == 0.0  # "1." "2." "3)" number the list; they are not figures in the text


def test_words_in_capitals_are_acronyms_and_emphasis(tables):
    f = _f("The IRS and the USA said NO to A plan.", tables)  # 10 words: IRS, USA, NO (a lone capital letter is not counted)
    assert f["capital_words"] == pytest.approx(3 / 10 * 100)


def test_sentences_that_open_with_a_conjunction_are_a_share_of_all_sentences(tables):
    f = _f("It rained all day. But we went out. and we got wet. So what? Nobody cared.", tables)
    assert f["conjunction_starts"] == pytest.approx(3 / 5)  # But, and, So
    assert _f("Sound advice is rare. Butter is not a conjunction. Sorry about that.", tables)["conjunction_starts"] == 0.0


def test_all_features_stay_finite_on_a_plain_sentence(tables):
    assert all(math.isfinite(v) for v in _f("A plain sentence with nothing special in it.", tables).values())


# ---------------------------------------------------------------- the two measurements that use the word tables
def test_word_evidence_is_the_average_log_ratio_of_the_passage_words(tables):
    text = "The cat said yes. Yes, the dog ran."
    assert _f(text, tables)["word_evidence"] == pytest.approx(tables.evidence.evidence(tokenize_words(text)))
    # "the" and "cat" were counted in the human texts, "yes" in the AI texts
    assert _f("Yes yes yes yes.", tables)["word_evidence"] > 0 > _f("The cat the cat.", tables)["word_evidence"]


def test_features_come_back_in_the_published_order(tables):
    assert tuple(_f("A plain sentence with nothing special in it.", tables)) == FEATURE_NAMES


def test_style_features_need_no_word_tables(tables):
    text = "Well, I don't know: is it really so? Yes, it is."
    style = style_features(text, tokenize_words(text))
    assert tuple(style) == STYLE_FEATURE_NAMES and len(STYLE_FEATURE_NAMES) == 16
    full = _f(text, tables)
    assert all(style[name] == full[name] for name in STYLE_FEATURE_NAMES)
