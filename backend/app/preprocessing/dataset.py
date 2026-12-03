"""Load and clean the labelled corpus. The raw CSV is only ever read, never modified.

ML STEP: data cleaning (step 1): empty texts, duplicates and very short texts are removed and counted.
SOLID: Single Responsibility (reads and cleans; never modifies the raw file).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from app.features.text_features import tokenize_words

_TEXT_COLUMNS = ("text", "content", "essay", "body")
_LABEL_COLUMNS = ("label", "author", "generated", "class", "target", "source", "is_ai")
_AI_VALUES = {"ai", "ai-generated", "ai_generated", "generated", "llm", "chatgpt", "machine", "1", "1.0", "true"}
_HUMAN_VALUES = {"human", "human-written", "human_written", "0", "0.0", "false"}


class DatasetError(ValueError):
    """The dataset file is missing or does not look like a labelled text corpus."""


@dataclass(frozen=True)
class CleaningReport:
    """How many rows each cleaning step removed."""
    rows_in: int
    empty_removed: int
    duplicates_removed: int
    too_short_removed: int
    rows_out: int
    class_counts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        """As a plain dictionary, for the model file."""
        return asdict(self)


def _find_column(columns: list[str], candidates: tuple[str, ...], explicit: str | None) -> str | None:
    if explicit is not None:
        return explicit if explicit in columns else None
    lowered = {c.lower(): c for c in columns}
    return next((lowered[c] for c in candidates if c in lowered), None)


def _to_binary_labels(series: pd.Series) -> pd.Series:
    """Map the label column to 1 = AI, 0 = human, refusing values we cannot interpret."""
    normalised = series.astype(str).str.strip().str.lower()
    mapped = normalised.map(lambda v: 1 if v in _AI_VALUES else 0 if v in _HUMAN_VALUES else None)
    unknown = sorted(set(normalised[mapped.isna()]))
    if unknown:
        raise DatasetError(f"Unrecognised label value(s): {unknown[:5]}. Expected AI/Human or 1/0.")
    return mapped.astype(int)


def clean_dataset(raw: pd.DataFrame, min_words: int) -> tuple[pd.DataFrame, CleaningReport]:
    """Drop empty, duplicate and too-short texts (in that order) and report how many of each."""
    rows_in = len(raw)
    df = raw.copy()  # keeps any extra column, such as the "source" a text came from

    df["text"] = df["text"].fillna("").astype(str).str.strip()
    non_empty = df["text"] != ""
    empty_removed = int((~non_empty).sum())
    df = df[non_empty]

    before = len(df)
    df = df.drop_duplicates(subset="text", keep="first")
    duplicates_removed = before - len(df)

    before = len(df)
    long_enough = df["text"].map(lambda t: len(tokenize_words(t)) >= min_words)
    df = df[long_enough]
    too_short_removed = before - len(df)

    df = df.reset_index(drop=True)
    report = CleaningReport(
        rows_in=rows_in,
        empty_removed=empty_removed,
        duplicates_removed=duplicates_removed,
        too_short_removed=too_short_removed,
        rows_out=len(df),
        class_counts={"human": int((df["label"] == 0).sum()), "ai": int((df["label"] == 1).sum())},
    )
    return df, report


def load_dataset(
    path: str | Path,
    text_col: str | None = None,
    label_col: str | None = None,
    min_words: int = 1,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Read a CSV and return a clean ``text`` / ``label`` frame (label 1 = AI) plus a cleaning report."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")

    raw = pd.read_csv(path)
    columns = [str(c) for c in raw.columns]
    text_name = _find_column(columns, _TEXT_COLUMNS, text_col)
    label_name = _find_column(columns, _LABEL_COLUMNS, label_col)
    if text_name is None:
        raise DatasetError(f"Could not find a text column among {columns}. Pass --text-col.")
    if label_name is None:
        raise DatasetError(f"Could not find a label column among {columns}. Pass --label-col.")

    frame = pd.DataFrame({"text": raw[text_name], "label": _to_binary_labels(raw[label_name])})
    return clean_dataset(frame, min_words=min_words)
