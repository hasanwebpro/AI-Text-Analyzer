"""The analysis service: text in, explained, passage-by-passage score out."""

import json
import math
import shutil

import pytest

from app.features.text_features import FEATURE_NAMES, TextTooShortError
from app.services.analyzer import Analyzer, TextTooLongError, verdict_for
from app.services.model_store import ModelNotAvailableError, ModelStore


@pytest.fixture(scope="module")
def analyzer(model_file):
    return Analyzer(ModelStore.load(model_file), max_chars=20_000)


@pytest.fixture(scope="module")
def long_text(human_like_text, ai_like_text) -> str:
    return " ".join([human_like_text, ai_like_text, human_like_text, ai_like_text])  # about 300 words


@pytest.mark.parametrize(
    "p,verdict",
    [(0.05, "likely_human"), (0.349, "likely_human"), (0.35, "uncertain"), (0.65, "uncertain"), (0.651, "likely_ai"), (0.99, "likely_ai")],
)
def test_verdict_bands(p, verdict):
    assert verdict_for(p) == verdict


def test_analysis_returns_every_feature_a_score_and_an_explanation(analyzer, ai_like_text):
    r = analyzer.analyze(ai_like_text)
    assert set(r["features"]) == set(FEATURE_NAMES)
    assert [c["feature"] for c in r["explanation"]["contributions"]] == list(FEATURE_NAMES)
    assert 0.0 <= r["score"]["probability_ai"] <= 1.0
    assert r["score"]["percent"] == pytest.approx(r["score"]["probability_ai"] * 100, abs=0.051)
    assert r["score"]["verdict"] in {"likely_human", "uncertain", "likely_ai"}
    assert r["word_count"] > 20 and r["sentence_count"] >= 1


def test_score_exposes_the_verdict_bands_so_the_ui_does_not_hard_code_them(analyzer, ai_like_text):
    assert analyzer.analyze(ai_like_text)["score"]["bands"] == {"likely_human_below": 0.35, "likely_ai_above": 0.65}


def test_a_long_text_is_reported_passage_by_passage_with_an_interval(analyzer, long_text):
    r = analyzer.analyze(long_text)
    assert len(r["passages"]) >= 3
    assert all({"start", "end", "word_count", "probability_ai", "log_odds", "features", "evidence"} <= p.keys() for p in r["passages"])
    assert all(0 <= p["start"] < p["end"] <= len(long_text) for p in r["passages"])
    interval = r["score"]["interval"]
    assert interval["low"] < r["score"]["probability_ai"] < interval["high"]


def test_a_short_text_has_one_passage_and_no_interval(analyzer, ai_like_text):
    r = analyzer.analyze(" ".join(ai_like_text.split()[:30]) + ".")
    assert len(r["passages"]) == 1 and r["score"]["interval"] is None


def test_the_score_is_the_starting_point_plus_the_evidence_then_calibrated(analyzer, long_text):
    e = analyzer.analyze(long_text)["explanation"]
    assert e["baseline_log_odds"] + sum(c["evidence"] for c in e["contributions"]) == pytest.approx(e["posterior_log_odds"], abs=1e-6)
    assert e["calibrated_log_odds"] == pytest.approx(e["calibration"]["slope"] * e["posterior_log_odds"] + e["calibration"]["intercept"])
    assert e["probability_ai"] == pytest.approx(1 / (1 + math.exp(-e["calibrated_log_odds"])))


def test_every_passage_can_be_explained_on_its_own(analyzer, long_text):
    r = analyzer.analyze(long_text)
    baseline = r["explanation"]["baseline_log_odds"]
    for p in r["passages"]:
        assert set(p["evidence"]) == set(FEATURE_NAMES) == set(p["features"])
        assert baseline + sum(p["evidence"].values()) == pytest.approx(p["log_odds"], abs=1e-2)  # rounded to 4 decimals each


def test_evidence_is_also_added_up_per_family_of_measurements(analyzer, long_text):
    e = analyzer.analyze(long_text)["explanation"]
    assert [f["key"] for f in e["families"]] == ["shape", "words", "specifics", "voice", "punctuation"]
    assert sum(f["evidence"] for f in e["families"]) == pytest.approx(sum(c["evidence"] for c in e["contributions"]))


def test_the_everyday_words_that_pulled_the_score_are_named(analyzer, ai_like_text, human_like_text):
    ai_words, human_words = analyzer.analyze(ai_like_text)["words"], analyzer.analyze(human_like_text)["words"]
    assert {"ai", "human", "other_share", "vocabulary_words", "total_words"} <= ai_words.keys()
    assert all({"word", "count", "evidence", "share"} <= w.keys() and w["share"] > 0 for w in ai_words["ai"])
    assert all(w["share"] < 0 for w in ai_words["human"])
    # the long words mark the synthetic "AI" texts, so they pull an AI-like text further toward AI than a human-like one
    assert sum(w["share"] for w in ai_words["ai"]) > sum(w["share"] for w in human_words["ai"])


def test_a_text_whose_passages_disagree_is_flagged_as_mixed(analyzer, human_like_text, ai_like_text):
    mixed = " ".join([human_like_text] * 3 + [ai_like_text] * 3)
    assert "mixed_text" in {w["code"] for w in analyzer.analyze(mixed)["warnings"]}
    assert "mixed_text" not in {w["code"] for w in analyzer.analyze(" ".join([ai_like_text] * 4))["warnings"]}


def test_prior_override_is_applied_and_reported(analyzer, ai_like_text):
    low, high = analyzer.analyze(ai_like_text, prior_ai=0.05), analyzer.analyze(ai_like_text, prior_ai=0.95)
    assert low["explanation"]["prior_ai"] == 0.05
    assert low["score"]["probability_ai"] < high["score"]["probability_ai"]


def test_prior_sensitivity_matches_a_direct_rescoring(analyzer, long_text):
    r = analyzer.analyze(long_text)
    s = r["prior_sensitivity"]
    assert [row["prior_ai"] for row in s] == [0.1, 0.5, 0.9]
    assert s[0]["probability_ai"] <= s[1]["probability_ai"] <= s[2]["probability_ai"]
    assert s[0]["probability_ai"] == pytest.approx(analyzer.analyze(long_text, prior_ai=0.1)["score"]["probability_ai"])


def test_narrative_has_one_plain_language_line_per_feature(analyzer, ai_like_text):
    n = analyzer.analyze(ai_like_text)["narrative"]
    assert [row["feature"] for row in n] == list(FEATURE_NAMES)
    assert all(len(row["text"]) > 20 for row in n)


def test_synthetic_ai_text_scores_higher_than_synthetic_human_text(analyzer, ai_like_text, human_like_text):
    assert analyzer.analyze(ai_like_text)["score"]["probability_ai"] > analyzer.analyze(human_like_text)["score"]["probability_ai"]


def test_response_reports_how_reliable_the_model_is(analyzer, ai_like_text):
    rel = analyzer.analyze(ai_like_text)["reliability"]
    assert {"balanced_accuracy", "specificity", "recall", "auc", "band", "n"} <= rel["length_matched"].keys()
    assert {"accuracy", "auc", "n", "recall", "specificity"} <= rel["text_level"].keys()


def test_response_never_echoes_the_submitted_text(analyzer, ai_like_text):
    assert ai_like_text[:40] not in json.dumps(analyzer.analyze(ai_like_text))  # offsets only; the client slices its own copy


def test_short_text_is_rejected(analyzer):
    with pytest.raises(TextTooShortError):
        analyzer.analyze("Only a few words here.")


def test_overlong_text_is_rejected(model_file):
    with pytest.raises(TextTooLongError):
        Analyzer(ModelStore.load(model_file), max_chars=100).analyze("word " * 100)


SPANISH = "Esta es una frase de ejemplo que muestra como escribimos en espanol todos los dias para hablar con otras personas de la ciudad. " * 4
URDU = "یہ ایک مثال ہے کہ کس طرح ہم اردو میں لکھتے ہیں اور دوسرے لوگوں سے بات کرتے ہیں۔ " * 6


def test_text_the_model_cannot_read_is_never_judged(analyzer):
    for text in (SPANISH, URDU):
        r = analyzer.analyze(text)
        assert r["warnings"][0]["code"] == "not_english" and "English" in r["warnings"][0]["message"]
        assert r["score"]["verdict"] == "uncertain" and r["score"]["verdict_label"] == "Can't tell"


def test_text_made_of_words_the_model_knows_is_not_flagged_as_foreign(analyzer, ai_like_text, human_like_text):
    for text in (ai_like_text, human_like_text):
        assert "not_english" not in {w["code"] for w in analyzer.analyze(text)["warnings"]}


def test_short_but_valid_text_carries_a_reliability_warning(analyzer, ai_like_text):
    r = analyzer.analyze(" ".join(ai_like_text.split()[:30]) + ".")
    assert "short_text" in {w["code"] for w in r["warnings"]}


def test_extreme_values_are_flagged_as_outside_training_range(analyzer):
    r = analyzer.analyze(("supercalifragilistic " * 40).strip() + ".")
    assert "outside_training_range" in {w["code"] for w in r["warnings"]}


def _strongest_and_weakest(analyzer, text):
    evidence = {c["feature"]: abs(c["evidence"]) for c in analyzer.analyze(text)["explanation"]["contributions"]}
    ranked = sorted(evidence, key=evidence.get)
    return ranked[-1], ranked[0], evidence


def test_length_confound_warning_appears_when_a_measurement_that_tracks_length_moved_this_score(model_file, ai_like_text):
    store = ModelStore.load(model_file)
    strongest, _, evidence = _strongest_and_weakest(Analyzer(store, 20_000), ai_like_text)
    assert evidence[strongest] >= 0.25  # the synthetic AI text is pushed hard by at least one measurement
    store.artifact["length_confound"]["correlation_with_word_count"][strongest] = -0.9
    warnings = Analyzer(store, 20_000).analyze(ai_like_text)["warnings"]
    assert "length_confound" in {w["code"] for w in warnings}


def test_a_length_tracking_measurement_that_barely_moved_the_score_is_not_worth_a_warning(model_file, ai_like_text):
    store = ModelStore.load(model_file)
    _, weakest, evidence = _strongest_and_weakest(Analyzer(store, 20_000), ai_like_text)
    assert evidence[weakest] < 0.25
    store.artifact["length_confound"]["correlation_with_word_count"] = {n: 0.0 for n in FEATURE_NAMES} | {weakest: 0.9}
    assert "length_confound" not in {w["code"] for w in Analyzer(store, 20_000).analyze(ai_like_text)["warnings"]}


def test_weak_length_correlation_does_not_warn(model_file, ai_like_text):
    store = ModelStore.load(model_file)
    store.artifact["length_confound"]["correlation_with_word_count"] = {n: 0.5 for n in FEATURE_NAMES}
    assert "length_confound" not in {w["code"] for w in Analyzer(store, 20_000).analyze(ai_like_text)["warnings"]}


# ---------------------------------------------------------------- the model file
def test_model_store_reports_missing_file(tmp_path):
    with pytest.raises(ModelNotAvailableError):
        ModelStore.load(tmp_path / "missing.json")


def test_model_store_rejects_corrupt_file(tmp_path):
    bad = tmp_path / "model.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelNotAvailableError):
        ModelStore.load(bad)


def test_model_store_rejects_unknown_schema_version(tmp_path, model_file):
    data = json.loads(model_file.read_text(encoding="utf-8"))
    data["schema_version"] = 999
    bad = tmp_path / "model.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    shutil.copy(model_file.with_suffix(".joblib"), tmp_path / "model.joblib")
    with pytest.raises(ModelNotAvailableError, match="schema"):
        ModelStore.load(bad)


def test_the_public_report_leaves_out_the_bulky_internals(model_file):
    report = ModelStore.load(model_file).report()
    assert "word_model" not in report and "reference_samples" not in report and "word_evidence" not in report
    assert len(report["features"]) == len(FEATURE_NAMES) and all("family" in f for f in report["features"])
    assert [f["key"] for f in report["feature_families"]] == ["shape", "words", "specifics", "voice", "punctuation"]


def test_the_public_report_shows_the_everyday_word_table_in_full(model_file):
    table = ModelStore.load(model_file).report()["word_table"]
    assert table["rows"] and {"word", "human_per_10k", "ai_per_10k", "evidence"} <= table["rows"][0].keys()
    assert table["rows"][0]["evidence"] >= table["rows"][-1]["evidence"]  # most AI-leaning first
    assert table["human_total"] > 0 and table["ai_total"] > 0 and table["min_share"] == 0.02


def test_model_store_needs_the_boosted_model_next_to_the_json(tmp_path, model_file):
    lonely = tmp_path / "model.json"
    lonely.write_text(model_file.read_text(encoding="utf-8"), encoding="utf-8")  # the JSON without its model.joblib
    with pytest.raises(ModelNotAvailableError, match="boosted model file is missing"):
        ModelStore.load(lonely)


def test_model_store_rejects_a_damaged_boosted_model_file(tmp_path, model_file):
    copy = tmp_path / "model.json"
    copy.write_text(model_file.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelNotAvailableError):
        ModelStore.load(copy)


def test_response_includes_real_timings_for_the_progress_screen(analyzer, long_text):
    t = analyzer.analyze(long_text)["timings_ms"]
    assert set(t) == {"passages", "features", "evidence", "calibration", "total"}
    assert all(v >= 0 for v in t.values()) and t["total"] >= t["features"]
