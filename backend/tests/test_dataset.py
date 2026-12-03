"""Loading and cleaning the labelled corpus (proposal section 4)."""

import pandas as pd
import pytest

from app.preprocessing.dataset import DatasetError, clean_dataset, load_dataset


def _write(tmp_path, df, name="d.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def test_load_detects_kaggle_columns_and_normalises_labels(tmp_path):
    df = pd.DataFrame({"Unnamed: 0": [0, 1], "Text": ["a b c", "d e f"], "Author": ["AI", "Human"]})
    out, report = load_dataset(_write(tmp_path, df))
    assert list(out.columns) == ["text", "label"]
    assert out["label"].tolist() == [1, 0]  # 1 = AI
    assert report.rows_in == 2 and report.rows_out == 2


def test_load_accepts_numeric_generated_column(tmp_path):
    df = pd.DataFrame({"text": ["x y", "z w"], "generated": [1, 0]})
    out, _ = load_dataset(_write(tmp_path, df))
    assert out["label"].tolist() == [1, 0]


def test_load_missing_columns_raises_clear_error(tmp_path):
    df = pd.DataFrame({"foo": ["x"], "bar": ["y"]})
    with pytest.raises(DatasetError, match="text column"):
        load_dataset(_write(tmp_path, df))


def test_load_unknown_label_value_raises(tmp_path):
    df = pd.DataFrame({"Text": ["a b"], "Author": ["robot-ish"]})
    with pytest.raises(DatasetError, match="label"):
        load_dataset(_write(tmp_path, df))


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.csv")


def test_clean_removes_empty_duplicate_and_short_texts_and_reports_counts():
    raw = pd.DataFrame(
        {
            "text": ["  ", None, "one two three four five six", "one two three four five six", " one two three four five six ", "tiny"],
            "label": [0, 1, 0, 0, 1, 1],
        }
    )
    out, report = clean_dataset(raw, min_words=5)
    assert len(out) == 1
    assert report.rows_in == 6
    assert report.empty_removed == 2
    assert report.duplicates_removed == 2  # exact + whitespace-variant duplicates
    assert report.too_short_removed == 1
    assert report.rows_out == 1
    assert report.class_counts == {"human": 1, "ai": 0}


def test_clean_strips_whitespace_from_texts():
    raw = pd.DataFrame({"text": ["  hello there my friend  "], "label": [0]})
    out, _ = clean_dataset(raw, min_words=1)
    assert out["text"].iloc[0] == "hello there my friend"


def test_original_file_is_not_modified(tmp_path):
    df = pd.DataFrame({"Text": ["a b c d", "a b c d"], "Author": ["AI", "AI"]})
    p = _write(tmp_path, df)
    before = p.read_bytes()
    load_dataset(p)
    assert p.read_bytes() == before  # the raw file stays untouched, as the proposal requires
