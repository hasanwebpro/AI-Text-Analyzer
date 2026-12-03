"""Word evidence: two word-frequency tables turned into a log-likelihood ratio per word (the Mosteller-Wallace idea)."""

import json
import math

import pytest

from app.features.word_evidence import WordEvidence, common_vocabulary

# 12 human words and 11 AI words. With the vocabulary below: human "other" words = 7, AI "other" words = 5.
HUMAN = [["i", "think", "the", "cat", "is", "fine"], ["i", "do", "not", "know", "the", "cat"]]
AI = [["however", "the", "cat", "is", "important"], ["however", "the", "dog", "is", "important", "overall"]]
VOCABULARY = ("the", "i", "however", "is")
SLOTS = len(VOCABULARY) + 1  # every other word shares one pooled slot


@pytest.fixture(scope="module")
def model() -> WordEvidence:
    return WordEvidence.fit(HUMAN, AI, VOCABULARY)


# ---------------------------------------------------------------- one word
def test_evidence_of_a_word_is_the_log_ratio_of_its_smoothed_probabilities(model):
    # "however": 2 of the 11 AI words, 0 of the 12 human words; add-one smoothing keeps the ratio finite
    expected = math.log((2 + 1) / (11 + SLOTS)) - math.log((0 + 1) / (12 + SLOTS))
    assert model.word("however") == pytest.approx(expected)
    assert model.word("however") > 0 > model.word("i")  # positive leans AI, negative leans human


def test_words_outside_the_vocabulary_share_one_pooled_slot(model):
    expected = math.log((5 + 1) / (11 + SLOTS)) - math.log((7 + 1) / (12 + SLOTS))
    assert model.word("zebra") == pytest.approx(expected)
    assert model.word("cat") == model.word("zebra")  # "cat" is a topic word, not in the vocabulary


def test_probabilities_in_each_group_sum_to_one(model):
    for group in ("human", "ai"):
        total = sum(model.probability(w, group) for w in VOCABULARY) + model.probability("any-other-word", group)
        assert total == pytest.approx(1.0)


def test_a_word_used_equally_often_by_both_groups_is_no_evidence():
    balanced = WordEvidence.fit([["a", "b"] * 10], [["a", "b"] * 10], ["a", "b"])
    assert balanced.word("a") == pytest.approx(0.0) and balanced.word("unseen") == pytest.approx(0.0)


# ---------------------------------------------------------------- a passage
def test_a_passage_is_scored_by_the_average_evidence_of_its_words(model):
    words = ["however", "the", "zebra"]
    assert model.evidence(words) == pytest.approx((model.word("however") + model.word("the") + model.word("zebra")) / 3)


def test_evidence_needs_at_least_one_word(model):
    with pytest.raises(ValueError):
        model.evidence([])


def test_strongest_words_are_ranked_by_their_total_pull_on_the_average(model):
    words = ["however", "however", "i", "the", "zebra", "zebra", "zebra"]
    strongest = model.strongest(words, limit=2)
    top_ai = strongest["ai"][0]
    assert top_ai["word"] == "however" and top_ai["count"] == 2
    assert top_ai["evidence"] == pytest.approx(model.word("however"))
    assert top_ai["share"] == pytest.approx(2 * model.word("however") / len(words))  # its part of the passage average
    assert strongest["human"][0]["word"] == "i" and strongest["human"][0]["share"] < 0
    named = [entry["word"] for side in ("ai", "human") for entry in strongest[side]]
    assert "zebra" not in named  # only vocabulary words are named; the rest are pooled
    assert strongest["vocabulary_words"] == 4 and strongest["total_words"] == 7
    assert len(strongest["ai"]) <= 2 and len(strongest["human"]) <= 2


def test_shares_of_every_word_add_up_to_the_passage_evidence(model):
    words = ["however", "i", "the", "is", "zebra"]
    strongest = model.strongest(words, limit=50)
    named = sum(e["share"] for side in ("ai", "human") for e in strongest[side])
    assert named + strongest["other_share"] == pytest.approx(model.evidence(words))


def test_words_with_negligible_evidence_are_not_named_but_still_counted():
    nearly_even = WordEvidence.fit([["a"] * 50 + ["b"] * 50], [["a"] * 52 + ["b"] * 30 + ["c"] * 18], ["a", "b"])
    assert abs(nearly_even.word("a")) < 0.1 < abs(nearly_even.word("b"))
    words = ["a", "a", "b", "zzz"]
    strongest = nearly_even.strongest(words, limit=5, min_evidence=0.1)
    assert [e["word"] for e in strongest["ai"] + strongest["human"]] == ["b"]
    assert strongest["vocabulary_words"] == 3  # "a" is still a vocabulary word, just not worth naming
    named = sum(e["share"] for side in ("ai", "human") for e in strongest[side])
    assert named + strongest["other_share"] == pytest.approx(nearly_even.evidence(words))  # nothing is lost from the total


# ---------------------------------------------------------------- the table shown to people
def test_table_lists_every_vocabulary_word_with_its_rate_in_each_group(model):
    table = {row["word"]: row for row in model.table()}
    assert set(table) == set(VOCABULARY)
    assert table["however"]["ai_per_10k"] == pytest.approx(2 / 11 * 10_000)
    assert table["however"]["human_per_10k"] == 0.0
    assert table["however"]["evidence"] == pytest.approx(model.word("however"))
    evidences = [row["evidence"] for row in model.table()]
    assert evidences == sorted(evidences, reverse=True)  # most AI-leaning first


def test_round_trip_through_json_keeps_every_number(model):
    restored = WordEvidence.from_dict(json.loads(json.dumps(model.to_dict())))
    for word in (*VOCABULARY, "zebra"):
        assert restored.word(word) == pytest.approx(model.word(word))
    assert restored.vocabulary == model.vocabulary


def test_fit_rejects_an_empty_group_or_an_empty_vocabulary():
    with pytest.raises(ValueError):
        WordEvidence.fit([], AI, VOCABULARY)
    with pytest.raises(ValueError):
        WordEvidence.fit(HUMAN, AI, [])


# ---------------------------------------------------------------- choosing the vocabulary
def test_vocabulary_keeps_only_words_common_in_every_kind_of_writing():
    by_kind = {
        "essays": [["the", "student", "however"], ["the", "student", "wrote"]],
        "chat": [["the", "lol", "however"], ["the", "lol"]],
    }
    # "student" and "lol" are common in one kind only: they would reveal the topic, not the writer
    assert common_vocabulary(by_kind, min_share=0.5) == ["the", "however"]


def test_vocabulary_counts_texts_not_repeats_and_skips_numbers():
    by_kind = {"a": [["yes"] * 9, ["no", "7"], ["no", "7"], ["no", "7"]], "b": [["no", "yes", "7"], ["no", "7"]]}
    # "yes" is repeated a lot but appears in only 1 of 4 texts of kind "a"; "7" is a number, not a word
    assert common_vocabulary(by_kind, min_share=0.5) == ["no"]


def test_vocabulary_can_be_capped_and_needs_at_least_one_kind():
    by_kind = {"a": [["x", "y", "z"], ["x", "y"], ["x"]]}
    assert common_vocabulary(by_kind, min_share=0.3, max_words=2) == ["x", "y"]
    with pytest.raises(ValueError):
        common_vocabulary({}, min_share=0.5)
