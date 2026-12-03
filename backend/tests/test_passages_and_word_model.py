"""Passages (the fixed-size unit of analysis) and the word-probability model behind 'word surprisal'."""

import math

import pytest

from app.features.passages import sentence_spans, split_into_passages
from app.features.text_features import split_sentences, tokenize_words
from app.features.word_model import WordModel


# ---------------------------------------------------------------- sentence spans
def test_sentence_spans_point_back_into_the_original_text():
    text = "  One two.  Three four five!\nSix?  "
    spans = sentence_spans(text)
    assert [text[a:b] for a, b in spans] == ["One two.", "Three four five!", "Six?"]


def test_split_sentences_is_built_on_the_same_spans():
    text = "Alpha beta. Gamma delta epsilon. Zeta."
    assert split_sentences(text) == [text[a:b] for a, b in sentence_spans(text)]


def test_sentence_spans_of_blank_text_is_empty():
    assert sentence_spans("  \n ") == []


# ---------------------------------------------------------------- passages
def _sentence(n_words: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n_words)) + "."


def test_short_text_is_one_passage_covering_the_whole_text():
    text = _sentence(25, "a")
    spans = split_into_passages(text, target_words=40)
    assert len(spans) == 1 and text[spans[0][0] : spans[0][1]] == text


def test_passages_close_once_they_reach_the_target_and_keep_whole_sentences():
    text = " ".join(_sentence(15, c) for c in "abcdefgh")  # 8 sentences x 15 words = 120 words
    spans = split_into_passages(text, target_words=40)
    pieces = [text[a:b] for a, b in spans]
    assert all(p.endswith(".") for p in pieces)  # never cut mid-sentence
    # 15-word sentences: 45 closes passage 1, 45 closes passage 2, and the 30-word leftover merges into it -> 45 + 75
    assert [len(tokenize_words(p)) for p in pieces] == [45, 75]


def test_short_leftover_is_merged_into_the_previous_passage():
    text = " ".join([_sentence(20, "a"), _sentence(20, "b"), _sentence(8, "c")])  # 20+20 closes at 40, leftover 8
    spans = split_into_passages(text, target_words=40)
    assert len(spans) == 1 and len(tokenize_words(text[spans[0][0] : spans[0][1]])) == 48


def test_passages_do_not_overlap_and_stay_in_order():
    text = " ".join(_sentence(13, f"w{i}x") for i in range(30))
    spans = split_into_passages(text, target_words=40)
    assert all(a < b for a, b in spans)
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    assert spans[0][0] == 0 and spans[-1][1] == len(text)


def test_one_very_long_sentence_is_a_single_passage():
    text = " ".join(f"w{i}" for i in range(90)) + "."
    assert len(split_into_passages(text, target_words=40)) == 1


# ---------------------------------------------------------------- word model
@pytest.fixture()
def model() -> WordModel:
    corpus = [["the", "cat", "sat"], ["the", "dog", "sat"], ["the", "cat", "ran"], ["a", "rare", "word"]]
    return WordModel.fit(corpus)


def test_frequent_words_are_less_surprising_than_rare_ones(model):
    assert model.surprisal(["the"]) < model.surprisal(["rare"])


def test_unknown_words_are_the_most_surprising(model):
    assert model.surprisal(["zzzunseen"]) > model.surprisal(["rare"])


def test_surprisal_is_the_mean_of_minus_log2_probability(model):
    expected = (model.surprisal(["the"]) + model.surprisal(["cat"])) / 2
    assert model.surprisal(["the", "cat"]) == pytest.approx(expected)


def test_probabilities_use_add_one_smoothing_and_sum_to_at_most_one(model):
    total = sum(2 ** -model.surprisal([w]) for w in model.vocabulary())
    assert 0.0 < total < 1.0  # the remainder belongs to unseen words
    # 'the' appears 3 times in 12 tokens; vocabulary has 8 types: (3+1)/(12+8+1)
    assert 2 ** -model.surprisal(["the"]) == pytest.approx(4 / 21)


def test_vocabulary_can_be_truncated_to_the_most_frequent_words():
    corpus = [["a"] * 5 + ["b"] * 3 + ["c"]]
    small = WordModel.fit(corpus, max_vocab=2)
    assert set(small.vocabulary()) == {"a", "b"}
    assert small.surprisal(["c"]) == pytest.approx(small.surprisal(["unseen"]))


def test_round_trip_through_json_keeps_scores(model):
    clone = WordModel.from_dict(model.to_dict())
    assert clone.surprisal(["the", "dog", "nope"]) == pytest.approx(model.surprisal(["the", "dog", "nope"]))


def test_empty_input_is_rejected(model):
    with pytest.raises(ValueError):
        model.surprisal([])
    with pytest.raises(ValueError):
        WordModel.fit([])


def test_surprisal_is_finite_for_any_word(model):
    assert math.isfinite(model.surprisal(["???"]))


def test_known_share_is_the_fraction_of_words_the_model_has_counted():
    model = WordModel.fit([["the", "cat", "sat"], ["the", "dog"]])
    assert model.known_share(["the", "cat", "zebra", "unicorn"]) == 0.5
    assert model.known_share(["the", "the"]) == 1.0 and model.known_share(["zebra"]) == 0.0


def test_known_share_needs_at_least_one_word():
    with pytest.raises(ValueError):
        WordModel.fit([["a", "b"]]).known_share([])
