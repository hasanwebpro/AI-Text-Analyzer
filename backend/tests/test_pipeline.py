"""The training pipeline: split -> passages -> measurements -> describe -> test -> fit -> compare -> calibrate -> evaluate."""

import json

import numpy as np
import pandas as pd
import pytest

from app.analysis.distributions import FAMILIES
from app.features.text_features import FEATURE_NAMES, STYLE_FEATURE_NAMES, TextTooShortError
from app.features.word_evidence import WordEvidence
from app.features.word_model import WordModel
from app.model_files import SCHEMA_VERSION
from app.preprocessing.dataset import clean_dataset
from app.training.pipeline import DEFAULT_BOOST_DEPTH, train, train_with_model
from app.training.split import assign_folds, stratified_split
from app.training.study_set import learn_tables, measure, passage_training_set, read_passages

FAST = {"seed": 42, "test_size": 0.2, "min_words": 20, "n_boot": 60, "cv_folds": 3, "boost_iterations": 40}


@pytest.fixture(scope="module")
def cleaned(synthetic_df):
    df = synthetic_df.rename(columns={"Text": "text"})
    df["label"] = (synthetic_df["Author"] == "AI").astype(int)
    out, _ = clean_dataset(df[["text", "label"]], min_words=20)
    return out


@pytest.fixture(scope="module")
def trained(cleaned):
    return train_with_model(cleaned, **FAST)


@pytest.fixture(scope="module")
def artifact(trained):
    return trained[0]


# ---------------------------------------------------------------- split and folds
def test_split_is_disjoint_complete_and_stratified():
    labels = np.array([0] * 80 + [1] * 120)
    train_idx, test_idx = stratified_split(labels, test_size=0.2, seed=1)
    assert set(train_idx).isdisjoint(test_idx) and len(train_idx) + len(test_idx) == 200
    assert labels[test_idx].sum() == 24 and (labels[test_idx] == 0).sum() == 16


def test_split_is_reproducible_for_same_seed_and_differs_across_seeds():
    labels = np.array([0, 1] * 50)
    a1, _ = stratified_split(labels, 0.2, seed=7)
    a2, _ = stratified_split(labels, 0.2, seed=7)
    b, _ = stratified_split(labels, 0.2, seed=8)
    assert np.array_equal(a1, a2) and not np.array_equal(a1, b)


def test_split_rejects_bad_test_size():
    with pytest.raises(ValueError):
        stratified_split(np.array([0, 1] * 10), test_size=1.5, seed=0)


def test_the_split_can_be_stratified_by_source_as_well_as_label():
    labels = np.array([0, 1] * 60)
    strata = np.array([0] * 40 + [1] * 40 + [2] * 40) * 2 + labels  # three sources, each human/AI balanced
    train_idx, test_idx = stratified_split(labels, 0.25, seed=1, strata=strata)
    assert set(train_idx).isdisjoint(test_idx) and len(train_idx) + len(test_idx) == 120
    for stratum in np.unique(strata):
        assert (strata[test_idx] == stratum).sum() == round((strata == stratum).sum() * 0.25)


def test_folds_spread_both_groups_evenly_and_are_reproducible():
    y = np.array([0] * 30 + [1] * 60)
    folds = assign_folds(y, 3, seed=5)
    for f in range(3):
        assert (folds[y == 0] == f).sum() == 10 and (folds[y == 1] == f).sum() == 20
    assert np.array_equal(folds, assign_folds(y, 3, seed=5)) and not np.array_equal(folds, assign_folds(y, 3, seed=6))


# ---------------------------------------------------------------- passages and cross-fitted word tables
TEXTS = [
    "I think the cat is fine and I do not know why you ask me about the cat again today.",
    "However the cat is important and overall the dog is important however you look at the matter today.",
    "I was not sure the dog is here but I think you know the cat and the dog well.",
    "Overall the matter is important however the cat and the dog are both important to you today.",
]
LABELS = np.array([0, 1, 0, 1])
KINDS = np.array(["notes", "notes", "notes", "notes"])


@pytest.fixture(scope="module")
def tiny():
    passages = read_passages(TEXTS, np.arange(4), passage_words=10, min_words=5)
    fold_of = np.array([0, 0, 1, 1])
    tables, by_fold = learn_tables(passages, LABELS, KINDS, np.arange(4), fold_of, folds=2, min_share=0.5)
    return passages, fold_of, tables, by_fold


def test_passages_keep_the_table_free_measurements_and_the_words(tiny):
    passages = tiny[0]
    assert len(passages.style) == len(passages.words) == len(passages.lengths) == 4
    assert passages.style[0].shape == (len(passages.words[0]), len(STYLE_FEATURE_NAMES))
    assert passages.lengths[0].tolist() == [len(w) for w in passages.words[0]]
    assert passages.text_words(0)[:4] == ["i", "think", "the", "cat"]


def test_reading_passages_rejects_a_text_that_is_too_short():
    with pytest.raises(TextTooShortError):
        read_passages(["Too short."], np.arange(1), passage_words=10, min_words=5)


def test_each_fold_table_is_counted_without_that_folds_texts(tiny):
    passages, fold_of, tables, by_fold = tiny
    vocabulary = tables.evidence.vocabulary
    words = [passages.text_words(i) for i in range(4)]
    for f in (0, 1):
        outside = [i for i in range(4) if fold_of[i] != f]
        expected = WordEvidence.fit([words[i] for i in outside if LABELS[i] == 0], [words[i] for i in outside if LABELS[i] == 1], vocabulary)
        assert by_fold[f].to_dict() == expected.to_dict()
    everything = WordEvidence.fit([words[0], words[2]], [words[1], words[3]], vocabulary)
    assert tables.evidence.to_dict() == everything.to_dict()


def test_a_text_is_measured_with_a_table_that_never_saw_its_label(tiny):
    passages, fold_of, tables, by_fold = tiny
    # text 1 is AI and says "however" twice. The table of its own fold has never seen "however" under the AI label there...
    own_fold_view = measure(passages, 1, tables.frequency, by_fold[fold_of[1]])
    leaky_view = measure(passages, 1, tables.frequency, tables.evidence)
    evidence_column = FEATURE_NAMES.index("word_evidence")
    # ...so the cross-fitted measurement is less extreme than the one from a table that counted this very text
    assert own_fold_view[:, evidence_column].mean() < leaky_view[:, evidence_column].mean()
    assert own_fold_view.shape == (len(passages.words[1]), len(FEATURE_NAMES))
    style_columns = [FEATURE_NAMES.index(n) for n in STYLE_FEATURE_NAMES]
    assert np.array_equal(own_fold_view[:, style_columns], passages.style[1])


def test_the_vocabulary_holds_only_words_common_to_every_text_kind(tiny):
    vocabulary = tiny[2].evidence.vocabulary
    assert "the" in vocabulary and "cat" in vocabulary
    assert "again" not in vocabulary  # in one text of four: below the 50% share asked for here


def test_every_kind_of_writing_and_group_gets_the_same_total_weight():
    # three texts with 1, 2 and 3 passages: one human text of kind "a", one AI text of kind "a" and one AI text of kind "b"
    matrices = [np.zeros((1, 2)), np.zeros((2, 2)), np.zeros((3, 2))]
    y, kinds = np.array([0, 1, 1]), np.array(["a", "a", "b"])
    x, labels, weights = passage_training_set(matrices, y, np.arange(3), kinds)
    assert x.shape == (6, 2) and labels.tolist() == [0, 1, 1, 1, 1, 1]
    cell = np.array(["a0", "a1", "a1", "b1", "b1", "b1"])
    totals = {c: weights[cell == c].sum() for c in ("a0", "a1", "b1")}
    assert totals["a0"] == pytest.approx(totals["a1"]) == pytest.approx(totals["b1"])  # the cell with three passages does not outweigh the others
    assert weights[1] == pytest.approx(weights[2])  # passages of one text share its weight equally


def test_within_a_cell_every_text_counts_once_however_long_it_is():
    matrices = [np.zeros((1, 2)), np.zeros((4, 2))]  # two human texts of the same kind
    _, _, weights = passage_training_set(matrices, np.array([0, 0]), np.arange(2), np.array(["a", "a"]))
    assert weights[0] == pytest.approx(weights[1:].sum())


# ---------------------------------------------------------------- artifact content
def test_artifact_has_the_current_schema_version_and_settings(artifact):
    assert artifact["schema_version"] == SCHEMA_VERSION
    assert artifact["settings"] == {**FAST, "passage_words": 40, "band": [40, 60], "boost_depth": DEFAULT_BOOST_DEPTH, "vocabulary_min_share": 0.02}


def test_split_counts_texts_and_passages(artifact):
    s = artifact["split"]
    assert s["train_rows"] + s["test_rows"] == 240 and abs(s["test_rows"] / 240 - 0.2) < 0.02
    assert s["test_passages"]["human"] >= s["test_counts"]["human"]  # every text gives at least one passage
    assert s["train_passages"] >= s["train_rows"]


def test_descriptive_stats_cover_every_feature_and_both_groups(artifact):
    assert list(artifact["descriptive"]) == list(FEATURE_NAMES)
    for f in FEATURE_NAMES:
        for g in ("human", "ai"):
            d = artifact["descriptive"][f][g]
            assert d["whisker_low"] <= d["q1"] <= d["median"] <= d["q3"] <= d["whisker_high"]


def test_hypothesis_tests_include_holm_and_a_non_parametric_check(artifact):
    for f in FEATURE_NAMES:
        t = artifact["hypothesis_tests"][f]
        assert t["p_holm"] >= t["p_value"] - 1e-15 and 0.0 <= t["p_holm"] <= 1.0
        assert 0.0 <= t["mann_whitney_p"] <= 1.0
        assert t["ci_low"] <= t["mean_difference"] <= t["ci_high"]
    assert artifact["hypothesis_tests"]["avg_word_length"]["significant"] is True  # different by construction


def test_word_evidence_separates_the_groups_even_though_it_is_cross_fitted(artifact):
    d = artifact["descriptive"]["word_evidence"]
    assert d["ai"]["mean"] > 0 > d["human"]["mean"]  # the AI texts use the long words far more often
    assert artifact["hypothesis_tests"]["word_evidence"]["significant_holm"] is True


def test_histograms_are_probability_densities(artifact):
    h = artifact["histograms"]["avg_word_length"]
    widths = np.diff(np.array(h["edges"]))
    for g in ("human", "ai"):
        assert 0.85 <= float((np.array(h[g]) * widths).sum()) <= 1.0 + 1e-9


def test_text_level_evaluation_covers_every_test_text(artifact):
    t = artifact["evaluation"]["text_level"]
    c = t["confusion"]
    assert c["true_positive"] + c["false_negative"] + c["true_negative"] + c["false_positive"] == artifact["split"]["test_rows"]
    assert 0.0 <= t["auc_ci_low"] <= t["auc"] <= t["auc_ci_high"] <= 1.0
    assert t["roc"]["fpr"][0] == 0.0 and t["roc"]["tpr"][-1] == 1.0
    assert c["accuracy"] > 0.8  # separable by construction


def test_length_matched_evaluation_reports_per_class_rates(artifact):
    m = artifact["evaluation"]["length_matched"]
    assert m["band"] == [40, 60] and m["n_human"] + m["n_ai"] == m["n"]
    assert m["balanced_accuracy"] == pytest.approx((m["recall"] + m["specificity"]) / 2)


def test_importance_scrambles_every_feature_and_reports_the_fall_in_auc(artifact):
    importance = artifact["importance"]
    assert importance["method"] == "permutation"
    assert [r["feature"] for r in importance["rows"]] == list(FEATURE_NAMES)
    baseline = importance["baseline"]["auc"]
    for r in importance["rows"]:
        assert 0.0 <= r["auc"] <= 1.0 and 0.0 <= r["accuracy"] <= 1.0
        assert r["auc_drop"] == pytest.approx(baseline - r["auc"])


def test_model_comparison_has_aic_and_bic_consistent_with_the_log_likelihood(artifact):
    mc = artifact["model_comparison"]
    n = artifact["split"]["train_rows"]
    for name in ("naive_bayes", "qda"):
        m = mc[name]
        assert m["aic"] == pytest.approx(2 * m["n_parameters"] - 2 * m["log_likelihood"])
        assert m["bic"] == pytest.approx(m["n_parameters"] * np.log(n) - 2 * m["log_likelihood"])
        assert 0.0 <= m["cv_auc"] <= 1.0 and m["cv_log_loss"] > 0
    assert mc["qda"]["n_parameters"] > mc["naive_bayes"]["n_parameters"]


def test_model_comparison_scores_the_boosted_trees_the_same_way(artifact):
    boosted = artifact["model_comparison"]["boosted"]
    assert boosted["n_trees"] == FAST["boost_iterations"] and boosted["max_depth"] == DEFAULT_BOOST_DEPTH == 5
    assert 0.0 <= boosted["cv_auc"] <= 1.0 and 0.0 <= boosted["cv_accuracy"] <= 1.0 and boosted["cv_log_loss"] > 0
    assert "aic" not in boosted  # trees have no likelihood, so no AIC


def test_calibration_block_is_finite_and_reports_before_and_after(artifact):
    c = artifact["calibration"]
    assert np.isfinite(c["slope"]) and np.isfinite(c["intercept"])
    assert len(c["reliability"]) == 10
    for key in ("log_loss", "brier", "ece"):
        assert c["test_before"][key] >= 0 and c["test_after"][key] >= 0


def test_distribution_fits_name_a_best_family_unless_the_feature_never_varies(artifact):
    for f in FEATURE_NAMES:
        for g in ("human", "ai"):
            fit = artifact["distribution_fits"][f][g]
            constant = artifact["descriptive"][f][g]["std"] == 0
            assert (fit["best"] is None and fit["fits"] == []) if constant else (fit["best"] in FAMILIES and len(fit["fits"]) >= 1)
    assert artifact["distribution_fits"]["avg_word_length"]["human"]["best"] in FAMILIES


def test_length_confound_diagnostic_uses_passage_word_counts(artifact):
    c = artifact["length_confound"]
    assert set(c["correlation_with_word_count"]) == set(FEATURE_NAMES)
    assert all(-1.0 <= r <= 1.0 for r in c["correlation_with_word_count"].values())
    assert {"human", "ai"} <= c["passage_word_count"].keys() and {"human", "ai"} <= c["text_word_count"].keys()


def test_independence_check_matrices_are_symmetric_with_unit_diagonal(artifact):
    k = len(FEATURE_NAMES)
    for g in ("human", "ai"):
        m = np.array(artifact["independence_check"][g])
        assert m.shape == (k, k) and np.allclose(m, m.T) and np.allclose(np.diag(m), 1.0)


def test_single_feature_bayes_posterior_equals_direct_counting(artifact):
    checked = 0
    for f in FEATURE_NAMES:
        b = artifact["single_feature_bayes"][f]
        if b["posterior"] is None:  # the feature never rises above its cut-off (it never varies): nothing to condition on
            continue
        assert b["posterior"] == pytest.approx(b["direct_posterior"], abs=1e-9)
        checked += 1
    assert checked >= 6


def test_reference_samples_are_bounded_and_the_word_tables_round_trip(artifact):
    for f in FEATURE_NAMES:
        for g in ("human", "ai"):
            assert 1 <= len(artifact["reference_samples"][f][g]) <= 500
    assert WordModel.from_dict(artifact["word_model"]).surprisal(["the"]) > 0
    evidence = WordEvidence.from_dict(artifact["word_evidence"])
    assert len(evidence.vocabulary) > 0 and artifact["word_evidence"]["min_share"] == 0.02


def test_the_artifact_records_the_scikit_learn_version_the_trees_were_trained_with(artifact):
    import sklearn

    assert artifact["environment"] == {"scikit_learn": sklearn.__version__}  # the trees are a pickle: only the same version can read them


def test_the_boosted_block_records_the_typical_text_the_explanation_starts_from(trained):
    artifact, model = trained
    b = artifact["boosted"]
    assert b["n_features"] == len(FEATURE_NAMES) == len(b["baseline"])
    assert b["baseline_log_odds"] == pytest.approx(model.baseline_log_odds)
    assert 0.0 < b["prior_ai"] < 1.0


def test_artifact_is_json_serialisable_with_no_nan_and_records_provenance(artifact):
    json.dumps(artifact, allow_nan=False)  # NaN is not valid JSON; a browser would refuse the whole file
    assert artifact["source"]["is_demo"] is False


def test_training_is_reproducible(cleaned, artifact):
    again = train(cleaned, **FAST)
    assert again["evaluation"] == artifact["evaluation"] and again["model"] == artifact["model"] and again["calibration"] == artifact["calibration"]


def test_train_requires_both_classes():
    df = pd.DataFrame({"text": ["word " * 30] * 10, "label": [0] * 10})
    with pytest.raises(ValueError, match="both"):
        train(df, **FAST)


# ---------------------------------------------------------------- several kinds of writing
@pytest.fixture(scope="module")
def two_source_artifact(cleaned):
    df = cleaned.copy()
    df["source"] = np.where(np.arange(len(df)) % 2 == 0, "kind-a", "kind-b")
    return train(df, **FAST)


def test_accuracy_is_reported_per_kind_of_writing(two_source_artifact):
    by = two_source_artifact["evaluation"]["by_source"]
    assert set(by) == {"kind-a", "kind-b"}
    for s in by.values():
        assert s["n"] == s["n_human"] + s["n_ai"] and 0.0 <= s["accuracy"] <= 1.0
        assert s["auc"] is None or 0.0 <= s["auc"] <= 1.0
        assert s["balanced_accuracy"] == pytest.approx((s["recall"] + s["specificity"]) / 2)


def test_every_kind_of_writing_is_in_both_the_study_and_the_test_set(two_source_artifact):
    counts = two_source_artifact["split"]["by_source"]
    assert all(c["train"] > 0 and c["test"] > 0 for c in counts.values())
    assert sum(c["test"] for c in counts.values()) == two_source_artifact["split"]["test_rows"]


def test_each_kind_is_also_scored_by_a_model_that_never_studied_it(two_source_artifact):
    unseen = two_source_artifact["evaluation"]["unseen_source"]
    seen = two_source_artifact["evaluation"]["by_source"]
    counts = two_source_artifact["split"]["by_source"]
    assert set(unseen) == {"kind-a", "kind-b"}
    for name, s in unseen.items():
        assert s["n"] == seen[name]["n"]  # the very same held-out texts, so the two rows can be compared
        other = "kind-b" if name == "kind-a" else "kind-a"
        assert s["study_texts"] == counts[other]["train"]  # learned from the other kind only
        assert 0.0 <= s["accuracy"] <= 1.0 and s["balanced_accuracy"] == pytest.approx((s["recall"] + s["specificity"]) / 2)
    assert all(s["accuracy"] > 0.8 for s in unseen.values())  # both kinds are drawn the same way here, so it carries over


def test_effect_sizes_are_reported_within_each_kind_of_writing(two_source_artifact):
    effects = two_source_artifact["effects_by_source"]
    assert list(effects) == list(FEATURE_NAMES)
    for name in FEATURE_NAMES:
        assert set(effects[name]) == {"kind-a", "kind-b"} and all(np.isfinite(d) for d in effects[name].values())
    overall = two_source_artifact["hypothesis_tests"]["avg_word_length"]["cohens_d"]
    # both kinds are drawn the same way here, so the gap points the same way in each as it does overall
    assert all(np.sign(d) == np.sign(overall) and abs(d) > 0.5 for d in effects["avg_word_length"].values())


def test_text_length_is_reported_for_each_kind_of_writing(two_source_artifact):
    by = two_source_artifact["length_confound"]["text_word_count_by_source"]
    assert set(by) == {"kind-a", "kind-b"}
    overall = two_source_artifact["length_confound"]["text_word_count"]
    for kind in by.values():
        assert kind["human"]["n"] > 0 and kind["ai"]["n"] > 0 and kind["human"]["mean"] > 0 and kind["ai"]["mean"] > 0
    # the study texts of the two kinds add up to the overall figures
    assert sum(k["human"]["n"] for k in by.values()) == overall["human"]["n"]
    assert sum(k["ai"]["n"] for k in by.values()) == overall["ai"]["n"]


def test_a_single_source_corpus_has_no_per_source_breakdown(artifact):
    assert artifact["evaluation"]["by_source"] == {} and artifact["evaluation"]["unseen_source"] == {}
    assert artifact["effects_by_source"] == {}
    assert artifact["length_confound"]["text_word_count_by_source"] == {}
