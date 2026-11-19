"""Configuration from the environment, and the remaining ways a model file can be broken."""

import json
import shutil
from pathlib import Path

import pytest

from app.config import Settings
from app.services.model_store import ModelNotAvailableError, ModelStore


def test_settings_defaults_are_safe_for_local_use():
    s = Settings()
    assert s.cors_origins == ("http://localhost:5173", "http://127.0.0.1:5173")
    assert s.max_content_length == 400_000 and s.max_text_chars == 100_000 and s.max_upload_bytes == 5_000_000
    assert s.rate_limit_per_minute >= 240  # a slider drag must not trip the limiter


def test_settings_read_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AITA_MODEL_PATH", str(tmp_path / "m.json"))
    monkeypatch.setenv("AITA_CORS_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("AITA_RATE_LIMIT_PER_MINUTE", "7")
    monkeypatch.setenv("AITA_MAX_TEXT_CHARS", "500")
    s = Settings.from_env()
    assert s.model_path == tmp_path / "m.json"
    assert s.cors_origins == ("https://a.example", "https://b.example")
    assert (s.rate_limit_per_minute, s.max_text_chars) == (7, 500)


def _broken_copy(model_file: Path, tmp_path: Path, mutate) -> Path:
    data = json.loads(model_file.read_text(encoding="utf-8"))
    mutate(data)
    out = tmp_path / "model.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    shutil.copy(model_file.with_suffix(".joblib"), tmp_path / "model.joblib")  # the trees travel with the JSON
    return out


def test_model_store_rejects_a_file_missing_sections(model_file, tmp_path):
    bad = _broken_copy(model_file, tmp_path, lambda d: d.pop("evaluation"))
    with pytest.raises(ModelNotAvailableError, match="missing sections"):
        ModelStore.load(bad)


def test_model_store_rejects_a_file_with_malformed_calibration(model_file, tmp_path):
    bad = _broken_copy(model_file, tmp_path, lambda d: d["calibration"].pop("slope"))
    with pytest.raises(ModelNotAvailableError, match="invalid"):
        ModelStore.load(bad)


def test_model_store_rejects_a_file_with_a_malformed_word_table(model_file, tmp_path):
    bad = _broken_copy(model_file, tmp_path, lambda d: d["word_evidence"].update(human_counts=[1, 2]))
    with pytest.raises(ModelNotAvailableError, match="invalid"):
        ModelStore.load(bad)


def test_a_model_trained_with_another_scikit_learn_minor_version_is_refused_with_the_fix(model_file, tmp_path):
    bad = _broken_copy(model_file, tmp_path, lambda d: d["environment"].update(scikit_learn="0.24.2"))
    with pytest.raises(ModelNotAvailableError, match=r"scikit-learn 0\.24\.2.*scikit-learn==0\.24\.2.*train\.py"):
        ModelStore.load(bad)


def test_a_patch_release_difference_is_fine(model_file, tmp_path):
    import sklearn

    major, minor = sklearn.__version__.split(".")[:2]
    ok = _broken_copy(model_file, tmp_path, lambda d: d["environment"].update(scikit_learn=f"{major}.{minor}.99"))
    assert ModelStore.load(ok).min_words > 0


def test_a_model_file_from_before_the_version_was_recorded_still_loads(model_file, tmp_path):
    older = _broken_copy(model_file, tmp_path, lambda d: d.pop("environment"))
    assert ModelStore.load(older).min_words > 0
