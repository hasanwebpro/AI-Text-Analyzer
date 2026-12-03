"""Glue between the CSV on disk, the pipeline, and the model file the web app loads.

ML STEP: runs the whole lifecycle and saves the model (data -> train -> model.json + model.joblib).
SOLID: Single Responsibility (files in, files out; the method itself is in pipeline.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.model_files import boosted_model_path
from app.preprocessing.corpus import build_corpus
from app.preprocessing.dataset import load_dataset
from app.training.pipeline import train_with_model


def find_dataset_csv(root: str | Path) -> Path | None:
    """First ``*.csv`` under ``root`` (kagglehub nests files several folders deep)."""
    return next(iter(sorted(Path(root).rglob("*.csv"))), None)


def find_llmgen_parquet(root: str | Path) -> Path | None:
    """The llm-generated-texts file (a ``.parquet``) under ``root``, if it has been downloaded."""
    return next(iter(sorted(Path(root).rglob("*.parquet"))), None)


def find_hc3_jsonl(root: str | Path) -> Path | None:
    """The HC3 file (``all.jsonl``) under ``root``, if it has been downloaded."""
    return next(iter(sorted(Path(root).rglob("all.jsonl"))), None)


def run_training(
    csv_path: str | Path | None,
    out_path: str | Path,
    seed: int = 42,
    test_size: float = 0.2,
    min_words: int = 20,
    text_col: str | None = None,
    label_col: str | None = None,
    dataset_name: str | None = None,
    hc3_path: str | Path | None = None,
    per_source_cap: int = 2000,
    boost_iterations: int = 300,
    llmgen_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load -> clean -> train -> save. Returns the artifact that was written.

    With only a CSV this trains on that one dataset. With an HC3 file and/or the llm-generated-texts file as well, it trains on all of
    them and reports accuracy per kind of writing.
    """
    csv_path, out_path = (Path(csv_path) if csv_path else None), Path(out_path)
    if hc3_path is None and llmgen_path is None:
        if csv_path is None:
            raise ValueError("Give a CSV file, an HC3 file, the llm-generated-texts file, or a combination.")
        frame, cleaning = load_dataset(csv_path, text_col, label_col, min_words=min_words)
        source = {"name": dataset_name or csv_path.stem, "file": csv_path.name}
    else:
        frame, cleaning = build_corpus(csv_path, hc3_path, per_source_cap, seed, min_words, llmgen_parquet=llmgen_path)
        parts = [(csv_path, "Kaggle abstracts"), (hc3_path, "HC3 answers"), (llmgen_path, "LLM essays, news and stories")]
        used = [(Path(f).name, label) for f, label in parts if f]
        source = {"name": dataset_name or " + ".join(label for _, label in used), "file": ", ".join(name for name, _ in used), "per_kind_cap": per_source_cap}
    artifact, boosted = train_with_model(
        frame, seed=seed, test_size=test_size, min_words=min_words, boost_iterations=boost_iterations,
        source={**source, "is_demo": False, "cleaning": cleaning.to_dict()},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    boosted.save(boosted_model_path(out_path))  # the trees live next to the JSON: model.json + model.joblib
    return artifact
