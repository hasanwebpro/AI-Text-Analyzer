"""Build one training corpus from three public datasets, so the model sees more than one kind of writing.

* **Kaggle "AI and Human Text Dataset"**: academic abstracts, human vs AI.
* **HC3 (Human ChatGPT Comparison Corpus)**: answers to the same question by a person and by ChatGPT, across
  finance, medicine, general questions, computer-science wiki and casual Reddit explanations.
* **llm-generated-texts** (artnitolog on Hugging Face): student essays, news articles and short stories written by people,
  and the same prompts answered by newer models (GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B, Command R+).

Each text keeps a ``source`` label, so accuracy can be reported per kind of writing instead of hidden in one average.

ML STEP: data collection and cleaning (step 1).
STATS: balanced sampling (one human and one AI text per question or prompt), removing formatting that would
leak the label.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.preprocessing.dataset import clean_dataset, load_dataset

KAGGLE_SOURCE = "kaggle-abstracts"
# The models whose texts are used. YandexGPT 3 Pro and GigaChat Pro are left out on purpose: in this dataset 5% to 13% of their
# answers are refusals, very short or not in English, and a third of GigaChat's answers are exact duplicates of each other.
LLMGEN_MODELS = ("GPT4 Turbo 2024-04-09", "GPT4 Omni", "Claude 3 Opus", "Llama3 70B", "Command R+")

_PLACEHOLDER_RE = re.compile(r"_URL_\d+_")
_ZERO_WIDTH_RE = re.compile("[​‌‍﻿]")
_QUOTED_RE = re.compile(r'"\s*([^"]*?)\s*"')
_CONTRACTION_RE = re.compile(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?%)\]}])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{])\s+")
_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")


def clean_hc3_text(text: str) -> str:
    """Undo the formatting of HC3's human answers.

    Those answers are pre-tokenised (``do n't``, ``" quoted "``, ``word .``) while ChatGPT's are not. Left alone, a model
    could "detect" that formatting instead of the writing, which would be fake accuracy. We put the text back the way a person types it.
    """
    text = _ZERO_WIDTH_RE.sub("", html.unescape(text))
    text = _PLACEHOLDER_RE.sub("", text)
    text = _QUOTED_RE.sub(r'"\1"', text)
    text = _CONTRACTION_RE.sub(r"\1", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
    return "\n".join(_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")).strip()


def load_hc3(path: str | Path, per_source_cap: int, seed: int) -> pd.DataFrame:
    """One human answer and one ChatGPT answer per question, at most ``per_source_cap`` questions per topic.

    Taking one of each per question keeps human and AI counts equal and avoids many answers to the same question.
    """
    by_source: dict[str, list[tuple[str, str]]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        humans, bots = row.get("human_answers") or [], row.get("chatgpt_answers") or []
        if humans and bots and str(humans[0]).strip() and str(bots[0]).strip():
            by_source.setdefault(row["source"], []).append((clean_hc3_text(str(humans[0])), clean_hc3_text(str(bots[0]))))

    records: list[dict[str, object]] = []
    for position, source in enumerate(sorted(by_source)):
        pairs = by_source[source]
        keep = np.random.default_rng(seed + position).permutation(len(pairs))[:per_source_cap]
        for i in sorted(keep):
            human, chatgpt = pairs[i]
            records.append({"text": human, "label": 0, "source": f"hc3-{source}"})
            records.append({"text": chatgpt, "label": 1, "source": f"hc3-{source}"})
    return pd.DataFrame.from_records(records, columns=["text", "label", "source"])


# A markdown title as the very first line: a heading ("# Title") or a line that is nothing but bold text ("**Title**").
_TITLE_LINE_RE = re.compile(r"\A\s*(?:#{1,6}[ \t]+[^\n]+|\*\*[^*\n]+\*\*)[ \t]*(?:\n|\Z)")
_HEADING_MARK_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+")
_BOLD_MARK_RE = re.compile(r"\*\*|__")
_ITALIC_RE = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")


def clean_llmgen_text(text: str) -> str:
    """Take out the formatting clues that have nothing to do with how a text is written.

    * U+FFFD replacement characters that a few downloads left behind.
    * Markdown: the models were asked for an essay or an article and often answered with a bold or "#" title and bold words; the
      human texts are plain. Markers go and the words stay, and a title line at the very start is dropped.
    * Paragraph breaks: the human texts separate paragraphs with one newline and the AI texts with a blank line, so every
      paragraph break becomes a blank line.
    """
    text = _TITLE_LINE_RE.sub("", text.replace("\N{REPLACEMENT CHARACTER}", ""), count=1)
    text = _HEADING_MARK_RE.sub("", text)
    text = _ITALIC_RE.sub(r"\1", _BOLD_MARK_RE.sub("", text))
    lines = (_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    return "\n\n".join(line for line in lines if line)


def load_llmgen(path: str | Path, per_source_cap: int, seed: int) -> pd.DataFrame:
    """One human text and one AI text per prompt, at most ``per_source_cap`` prompts per kind of writing.

    The AI text comes from one of the five supported models, chosen at random for each prompt, so every model is represented
    and human and AI counts stay equal. Needs ``pyarrow`` to read the parquet file.
    """
    frame = pd.read_parquet(path, columns=["dataset_name", "human", *LLMGEN_MODELS])
    records: list[dict[str, object]] = []
    for position, domain in enumerate(sorted(frame["dataset_name"].unique())):
        rows = frame[frame["dataset_name"] == domain].reset_index(drop=True)
        rng = np.random.default_rng(seed + 100 + position)
        models = rng.integers(0, len(LLMGEN_MODELS), len(rows))
        for i in sorted(rng.permutation(len(rows))[:per_source_cap]):
            human, ai = rows.at[i, "human"], rows.at[i, LLMGEN_MODELS[models[i]]]
            if not (isinstance(human, str) and human.strip() and isinstance(ai, str) and ai.strip()):
                continue
            records.append({"text": clean_llmgen_text(human), "label": 0, "source": f"llmgen-{domain}"})
            records.append({"text": clean_llmgen_text(ai), "label": 1, "source": f"llmgen-{domain}"})
    return pd.DataFrame.from_records(records, columns=["text", "label", "source"])


@dataclass(frozen=True)
class CorpusReport:
    """How many texts each cleaning step removed."""
    rows_in: int
    empty_removed: int
    duplicates_removed: int
    too_short_removed: int
    rows_out: int
    class_counts: dict[str, int]
    rows_by_source: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        """As a plain dictionary, for the model file."""
        return asdict(self)


def build_corpus(
    kaggle_csv: str | Path | None,
    hc3_jsonl: str | Path | None,
    per_source_cap: int,
    seed: int,
    min_words: int,
    llmgen_parquet: str | Path | None = None,
) -> tuple[pd.DataFrame, CorpusReport]:
    """Combine the available datasets into one clean ``text`` / ``label`` / ``source`` frame."""
    parts: list[pd.DataFrame] = []
    if kaggle_csv is not None:
        kaggle, _ = load_dataset(kaggle_csv, min_words=1)
        parts.append(kaggle.assign(source=KAGGLE_SOURCE))
    if hc3_jsonl is not None:
        parts.append(load_hc3(hc3_jsonl, per_source_cap, seed))
    if llmgen_parquet is not None:
        parts.append(load_llmgen(llmgen_parquet, per_source_cap, seed))
    if not parts:
        raise ValueError("Give at least one dataset: a Kaggle CSV, an HC3 file or the llm-generated-texts file.")

    df, cleaning = clean_dataset(pd.concat(parts, ignore_index=True), min_words=min_words)
    report = CorpusReport(
        rows_in=cleaning.rows_in,
        empty_removed=cleaning.empty_removed,
        duplicates_removed=cleaning.duplicates_removed,
        too_short_removed=cleaning.too_short_removed,
        rows_out=cleaning.rows_out,
        class_counts=cleaning.class_counts,
        rows_by_source={s: int(n) for s, n in df["source"].value_counts().sort_index().items()},
    )
    return df, report
