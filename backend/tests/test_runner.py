"""End to end: CSV on disk -> trained model file on disk."""

import json

from app.services.model_store import ModelStore
from app.training.runner import boosted_model_path, find_dataset_csv, find_llmgen_parquet, run_training


def test_run_training_writes_artifact_with_provenance(tmp_path, synthetic_df):
    csv = tmp_path / "corpus.csv"
    synthetic_df.to_csv(csv, index=False)
    before = csv.read_bytes()
    out = tmp_path / "out" / "model.json"

    artifact = run_training(csv, out, seed=3, test_size=0.2, min_words=20, boost_iterations=40)

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["settings"]["seed"] == 3
    assert saved["source"]["file"] == "corpus.csv"
    assert saved["source"]["cleaning"]["rows_out"] == 240
    assert saved["source"]["is_demo"] is False
    assert saved["evaluation"] == artifact["evaluation"]
    assert csv.read_bytes() == before  # raw data untouched


def test_run_training_saves_the_boosted_model_next_to_the_json_and_the_pair_loads(tmp_path, synthetic_df):
    csv = tmp_path / "corpus.csv"
    synthetic_df.to_csv(csv, index=False)
    out = tmp_path / "model.json"
    artifact = run_training(csv, out, seed=3, test_size=0.2, min_words=20, boost_iterations=40)

    assert boosted_model_path(out) == tmp_path / "model.joblib" and boosted_model_path(out).is_file()
    store = ModelStore.load(out)  # what the web app does at start-up
    assert store.model.baseline_log_odds == artifact["boosted"]["baseline_log_odds"]
    assert artifact["settings"]["boost_iterations"] == 40


def test_find_dataset_csv_picks_the_csv_under_a_directory(tmp_path):
    nested = tmp_path / "datasets" / "x" / "versions" / "1"
    nested.mkdir(parents=True)
    (nested / "data.csv").write_text("a,b\n1,2\n")
    assert find_dataset_csv(tmp_path).name == "data.csv"


def test_find_dataset_csv_returns_none_when_absent(tmp_path):
    assert find_dataset_csv(tmp_path) is None


def test_find_llmgen_parquet_picks_the_parquet_file_under_a_directory(tmp_path):
    nested = tmp_path / "llmgen"
    nested.mkdir()
    (nested / "train-00000-of-00001.parquet").write_bytes(b"PAR1")
    (nested / "notes.txt").write_text("not data")
    assert find_llmgen_parquet(tmp_path).name == "train-00000-of-00001.parquet"
    assert find_llmgen_parquet(tmp_path / "missing") is None


def test_run_training_on_the_llm_generated_texts_alone_names_its_source_and_reports_every_kind(tmp_path, llmgen_file):
    out = tmp_path / "model.json"
    artifact = run_training(None, out, seed=3, test_size=0.2, min_words=20, llmgen_path=llmgen_file, per_source_cap=50, boost_iterations=20)
    assert artifact["source"]["name"] == "LLM essays, news and stories"
    assert artifact["source"]["file"] == llmgen_file.name and artifact["source"]["per_kind_cap"] == 50
    assert set(artifact["split"]["by_source"]) == {"llmgen-essay", "llmgen-reuters", "llmgen-wp"}
    assert set(artifact["evaluation"]["unseen_source"]) == set(artifact["split"]["by_source"])
    assert ModelStore.load(out).report()["source"]["cleaning"]["rows_out"] == artifact["source"]["cleaning"]["rows_out"] == 300  # 3 kinds x 50 prompts x 2 texts


def test_run_training_needs_at_least_one_dataset(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="Give a CSV file"):
        run_training(None, tmp_path / "m.json")
