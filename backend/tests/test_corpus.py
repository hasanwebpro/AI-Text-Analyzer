"""Building one training corpus from the Kaggle abstracts and the HC3 human-vs-ChatGPT answers."""

import json

import pandas as pd
import pytest

from app.preprocessing.corpus import build_corpus, clean_hc3_text, load_hc3

LONG_H = "I really do not like how this works at all and honestly the whole thing feels a bit silly to me when you think about it."
LONG_C = "There are several important factors to consider when evaluating this topic, and each of them plays a significant role in the outcome."


def _write_hc3(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def _question(source, i, human=LONG_H, chatgpt=LONG_C):
    return {"question": f"q{i}", "source": source, "index": i, "human_answers": [f"{human} {i}"], "chatgpt_answers": [f"{chatgpt} {i}"]}


# ---------------------------------------------------------------- cleaning dataset artifacts
def test_pre_tokenised_contractions_and_punctuation_are_put_back_together():
    assert clean_hc3_text("That 's what I do n't like , really .") == "That's what I don't like, really."


def test_spaces_inside_quotes_and_brackets_are_removed():
    assert clean_hc3_text('He said " Best Seller " ( 2019 ) was fine .') == 'He said "Best Seller" (2019) was fine.'


def test_placeholders_html_entities_and_extra_whitespace_are_cleaned():
    assert clean_hc3_text("See _URL_0_ for more &gt; details&#x200B;   here") == "See for more > details here"


def test_cleaning_leaves_ordinary_text_untouched():
    text = "This is already fine, with a comma. And a second sentence!"
    assert clean_hc3_text(text) == text


def test_cleaning_removes_the_formatting_clue_that_would_give_the_answer_away():
    # the human side of HC3 is pre-tokenised and the ChatGPT side is not; after cleaning, neither carries that clue
    for cleaned in (clean_hc3_text("It 's a thing , yes ."), clean_hc3_text("It's a thing, yes.")):
        assert " ." not in cleaned and " ," not in cleaned and " 's" not in cleaned


# ---------------------------------------------------------------- reading HC3
def test_each_question_gives_one_human_and_one_chatgpt_text_with_labels_and_source(tmp_path):
    path = _write_hc3(tmp_path / "hc3.jsonl", [_question("finance", 1), _question("finance", 2)])
    df = load_hc3(path, per_source_cap=10, seed=1)
    assert list(df.columns) == ["text", "label", "source"]
    assert len(df) == 4 and df["label"].tolist().count(1) == 2 and set(df["source"]) == {"hc3-finance"}


def test_a_question_missing_either_answer_is_skipped(tmp_path):
    rows = [_question("finance", 1), {**_question("finance", 2), "chatgpt_answers": []}, {**_question("finance", 3), "human_answers": []}]
    assert len(load_hc3(_write_hc3(tmp_path / "h.jsonl", rows), per_source_cap=10, seed=1)) == 2


def test_the_cap_applies_per_source_and_is_repeatable(tmp_path):
    rows = [_question("reddit_eli5", i) for i in range(30)] + [_question("medicine", i) for i in range(5)]
    path = _write_hc3(tmp_path / "h.jsonl", rows)
    a, b = load_hc3(path, per_source_cap=8, seed=3), load_hc3(path, per_source_cap=8, seed=3)
    assert a["source"].value_counts().to_dict() == {"hc3-reddit_eli5": 16, "hc3-medicine": 10}
    assert a["text"].tolist() == b["text"].tolist()


def test_a_different_seed_picks_different_questions(tmp_path):
    path = _write_hc3(tmp_path / "h.jsonl", [_question("reddit_eli5", i) for i in range(40)])
    assert load_hc3(path, 8, seed=1)["text"].tolist() != load_hc3(path, 8, seed=2)["text"].tolist()


def test_human_and_ai_counts_stay_equal_in_every_source(tmp_path):
    rows = [_question("finance", i) for i in range(12)] + [_question("open_qa", i) for i in range(7)]
    df = load_hc3(_write_hc3(tmp_path / "h.jsonl", rows), per_source_cap=9, seed=1)
    for _, g in df.groupby("source"):
        assert (g["label"] == 1).sum() == (g["label"] == 0).sum()


# ---------------------------------------------------------------- the combined corpus
def _kaggle(path):
    pd.DataFrame(
        {"Text": [f"{LONG_C} abstract number {i}." for i in range(3)] + [f"{LONG_H} human abstract {i}." for i in range(3)], "Author": ["AI"] * 3 + ["Human"] * 3}
    ).to_csv(path, index=False)
    return path


def test_the_corpus_combines_both_sources_and_labels_each_text_with_its_origin(tmp_path):
    hc3 = _write_hc3(tmp_path / "h.jsonl", [_question("finance", i) for i in range(4)])
    df, report = build_corpus(_kaggle(tmp_path / "k.csv"), hc3, per_source_cap=10, seed=1, min_words=5)
    assert set(df["source"]) == {"kaggle-abstracts", "hc3-finance"}
    assert report.rows_by_source == {"kaggle-abstracts": 6, "hc3-finance": 8}
    assert report.class_counts == {"human": 7, "ai": 7}


def test_the_corpus_works_with_the_kaggle_data_alone(tmp_path):
    df, report = build_corpus(_kaggle(tmp_path / "k.csv"), None, per_source_cap=10, seed=1, min_words=5)
    assert set(df["source"]) == {"kaggle-abstracts"} and report.rows_out == 6


def test_short_and_duplicate_texts_are_dropped_across_sources(tmp_path):
    rows = [_question("finance", 1), {**_question("finance", 2), "human_answers": ["too short"]}, {**_question("finance", 1), "index": 99}]
    df, report = build_corpus(None, _write_hc3(tmp_path / "h.jsonl", rows), per_source_cap=10, seed=1, min_words=10)
    assert report.too_short_removed == 1 and report.duplicates_removed == 2
    assert len(df) == 3  # six texts, minus two duplicates and one that is too short


def test_it_needs_at_least_one_source(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        build_corpus(None, None, per_source_cap=10, seed=1, min_words=5)


# ---------------------------------------------------------------- the LLM-generated essays, news and stories
from app.preprocessing.corpus import LLMGEN_MODELS, clean_llmgen_text, load_llmgen  # noqa: E402

GOOD_AI = "The committee announced that the new policy will take effect next month, and officials expect the change to benefit local residents greatly."
GOOD_HUMAN = "Honestly nobody on the street seemed to know what the committee had decided, and the few who did were not especially pleased about it."
ALL_COLUMNS = [*LLMGEN_MODELS, "YandexGPT 3 Pro", "GigaChat Pro"]


def _write_llmgen(path, domains=("essay", "reuters"), per_domain=6, **overrides):
    rows = []
    for domain in domains:
        for i in range(per_domain):
            row = {"dataset_name": domain, "id": i + 1, "prompt": f"Write about {domain} {i}", "human": f"{GOOD_HUMAN} {domain} {i}"}
            row.update({model: f"{GOOD_AI} {model} {domain} {i}" for model in ALL_COLUMNS})
            rows.append({**row, **{k: v(domain, i) if callable(v) else v for k, v in overrides.items()}})
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_replacement_characters_from_a_broken_download_are_removed():
    assert clean_llmgen_text("Salt Lake City, UT \ufffd a big move.\nNo, no\ufffd she said.") == "Salt Lake City, UT a big move.\n\nNo, no she said."


def test_a_markdown_title_at_the_start_is_dropped_because_only_the_prompted_models_wrote_one():
    assert clean_llmgen_text("**Essay on the Business Form of a Company**\n\nA company is a legal entity.") == "A company is a legal entity."
    assert clean_llmgen_text("# A Heading\n\nText here.") == "Text here."


def test_a_plain_first_line_is_kept_because_a_person_may_have_written_it():
    assert clean_llmgen_text("Plain Title\n\nBody text here.") == "Plain Title\n\nBody text here."


def test_emphasis_markers_go_but_the_words_stay():
    assert clean_llmgen_text("It is a **very** big deal, and *really* so, said __someone__.") == "It is a very big deal, and really so, said someone."
    assert clean_llmgen_text("**This matters.** The rest of it follows.") == "This matters. The rest of it follows."  # not a title: it has more on the line


def test_heading_marks_further_down_are_removed_and_list_bullets_are_kept():
    assert clean_llmgen_text("Intro text.\n\n## Section\nMore text.\n* item one\n* item two") == "Intro text.\n\nSection\n\nMore text.\n\n* item one\n\n* item two"


def test_paragraphs_look_the_same_whatever_separated_them():
    # the human texts of this dataset separate paragraphs with one newline, the AI texts with a blank line: that says nothing about the writer
    assert clean_llmgen_text("One paragraph.\nTwo paragraph.") == clean_llmgen_text("One paragraph.\n\n\nTwo paragraph.") == "One paragraph.\n\nTwo paragraph."


def test_cleaning_leaves_ordinary_llmgen_text_alone():
    assert clean_llmgen_text("A plain sentence, with a comma.\n\nAnd a new paragraph.") == "A plain sentence, with a comma.\n\nAnd a new paragraph."


def test_every_prompt_gives_one_human_text_and_one_text_from_one_of_the_supported_models(tmp_path):
    df = load_llmgen(_write_llmgen(tmp_path / "t.parquet"), per_source_cap=100, seed=1)
    assert list(df.columns) == ["text", "label", "source"]
    assert len(df) == 24 and df["label"].tolist().count(0) == 12 and df["label"].tolist().count(1) == 12
    assert set(df["source"]) == {"llmgen-essay", "llmgen-reuters"}
    ai_texts = df.loc[df["label"] == 1, "text"].tolist()
    assert all(any(model in t for model in LLMGEN_MODELS) for t in ai_texts)
    assert not any("YandexGPT" in t or "GigaChat" in t for t in ai_texts)  # frequent refusals, very short and duplicated: left out on purpose


def test_the_model_is_chosen_at_random_per_prompt_and_repeatably(tmp_path):
    path = _write_llmgen(tmp_path / "t.parquet", per_domain=40)
    first, again, other = (load_llmgen(path, 100, seed=s) for s in (1, 1, 2))
    def chosen(d):
        return [next(m for m in LLMGEN_MODELS if m in t) for t in d.loc[d["label"] == 1, "text"]]

    assert chosen(first) == chosen(again) and chosen(first) != chosen(other)
    assert len(set(chosen(first))) >= 4  # all five models show up across 80 prompts


def test_the_cap_limits_the_prompts_used_per_kind_of_writing(tmp_path):
    df = load_llmgen(_write_llmgen(tmp_path / "t.parquet", per_domain=10), per_source_cap=3, seed=1)
    assert df["source"].value_counts().to_dict() == {"llmgen-essay": 6, "llmgen-reuters": 6}


def test_a_prompt_with_an_empty_text_on_either_side_is_skipped(tmp_path):
    path = _write_llmgen(tmp_path / "t.parquet", per_domain=4, human=lambda d, i: "" if i == 0 else f"{GOOD_HUMAN} {d} {i}")
    assert len(load_llmgen(path, 100, seed=1)) == 2 * 2 * 3  # prompt 0 of each domain is gone


def test_texts_are_cleaned_when_they_are_read(tmp_path):
    path = _write_llmgen(tmp_path / "t.parquet", per_domain=2, human=lambda d, i: f"{GOOD_HUMAN} \ufffd {d} {i}")
    assert not any("\ufffd" in t for t in load_llmgen(path, 100, seed=1)["text"])


def test_the_corpus_builder_adds_the_llmgen_kinds_next_to_the_others(tmp_path):
    csv = tmp_path / "k.csv"
    pd.DataFrame({"Text": [f"Abstract of a study. {LONG_H} {i}" for i in range(6)] + [f"Abstract of a study. {LONG_C} {i}" for i in range(6)], "Author": ["Human"] * 6 + ["AI"] * 6}).to_csv(csv, index=False)
    hc3 = _write_hc3(tmp_path / "hc3.jsonl", [_question("finance", i) for i in range(5)])
    df, report = build_corpus(csv, hc3, per_source_cap=10, seed=1, min_words=5, llmgen_parquet=_write_llmgen(tmp_path / "t.parquet"))
    assert set(df["source"]) == {"kaggle-abstracts", "hc3-finance", "llmgen-essay", "llmgen-reuters"}
    assert report.rows_by_source["llmgen-essay"] == 12 and report.rows_out == len(df)
