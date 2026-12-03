"""The scoring model: boosted decision trees, explained with Shapley values."""

import numpy as np
import pytest

from app.classifiers.boosted_trees import BoostedModel

NAMES = ("signal", "noise_a", "noise_b", "interacts")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 1200
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 4))
    X[:, 0] += 2.0 * y  # an informative feature
    X[:, 3] = np.where(y == 1, X[:, 3] + 1.5, X[:, 3] - 1.5) * np.sign(X[:, 1] + 1e-9)  # informative only together with noise_a: an interaction
    return X, y


@pytest.fixture(scope="module")
def model(data):
    X, y = data
    return BoostedModel.fit(NAMES, X, y, seed=1, max_iter=150)


def test_it_separates_classes_that_depend_on_a_feature(model, data):
    X, y = data
    assert ((model.log_odds(X) > 0) == y).mean() > 0.93


def test_it_learns_a_relationship_that_a_bell_curve_per_class_cannot(model, data):
    """Feature 3 only means something together with feature 1. Naive Bayes sees two overlapping bell curves and is at chance."""
    from app.classifiers.naive_bayes import GaussianNaiveBayes

    X, y = data
    rng = np.random.default_rng(5)
    y_new = rng.integers(0, 2, 1500)
    X_new = rng.normal(size=(1500, 4))
    X_new[:, 3] = np.where(y_new == 1, X_new[:, 3] + 1.5, X_new[:, 3] - 1.5) * np.sign(X_new[:, 1] + 1e-9)
    X_new[:, 0] = 0.0  # remove the easy signal so only the interaction is left

    trees = BoostedModel.fit(NAMES, np.where(np.arange(4) == 0, 0.0, X), y, seed=1, max_iter=150)
    nb = GaussianNaiveBayes.fit(NAMES, X[y == 0], X[y == 1], evidence_cap=None)
    trees_acc = ((trees.log_odds(X_new) > 0) == y_new).mean()
    nb_acc = ((nb.log_odds(X_new) > 0) == y_new).mean()
    assert trees_acc > 0.68 and nb_acc < 0.62


def test_the_baseline_is_the_typical_value_of_each_feature(model, data):
    X, _ = data
    assert model.baseline == pytest.approx(np.median(X, axis=0))


def test_contributions_add_up_exactly_to_the_score_minus_the_baseline_score(model, data):
    X, _ = data
    for row in X[:12]:
        phi = model.explain(row, n_permutations=24, seed=3)
        assert phi.sum() == pytest.approx(float(model.log_odds(row[None, :])[0]) - model.baseline_log_odds, abs=1e-9)


def test_the_informative_feature_gets_the_biggest_contribution_on_average(model, data):
    X, _ = data
    mean_abs = np.mean([np.abs(model.explain(r, n_permutations=32, seed=1)) for r in X[:40]], axis=0)
    assert np.argmax(mean_abs) == 0 and mean_abs[1] < mean_abs[0] and mean_abs[2] < mean_abs[0]


def test_a_feature_that_is_typical_contributes_nothing(model):
    x = model.baseline.copy()
    x[0] = model.baseline[0] + 4.0  # only the signal moves away from typical
    phi = model.explain(x, n_permutations=32, seed=1)
    assert phi[0] > 1.0 and np.all(np.abs(phi[1:3]) < 1e-9)  # unused-by-this-change features add nothing here


def test_the_same_seed_gives_the_same_explanation(model, data):
    row = data[0][0]
    assert model.explain(row, 16, seed=9) == pytest.approx(model.explain(row, 16, seed=9))


def test_a_model_survives_being_saved_and_loaded(model, data, tmp_path):
    X, _ = data
    model.save(tmp_path / "m.joblib")
    clone = BoostedModel.load(tmp_path / "m.joblib")
    assert clone.log_odds(X[:50]) == pytest.approx(model.log_odds(X[:50]))
    assert clone.feature_names == model.feature_names and clone.baseline == pytest.approx(model.baseline)


def test_sample_weights_change_what_is_learned(data):
    X, y = data
    even = BoostedModel.fit(NAMES, X, y, seed=1, max_iter=40)
    skew = BoostedModel.fit(NAMES, X, y, sample_weight=np.where(y == 1, 5.0, 1.0), seed=1, max_iter=40)
    assert skew.log_odds(X).mean() > even.log_odds(X).mean()


def test_wrong_number_of_features_is_rejected(model):
    with pytest.raises(ValueError):
        model.log_odds(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        model.explain(np.zeros(2))


# ---------------------------------------------------------------- explaining many passages at once
def test_explaining_many_rows_at_once_matches_explaining_them_one_by_one(model, data):
    X, _ = data
    together = model.explain_many(X[:7], n_permutations=16, seed=3)
    assert together.shape == (7, 4)
    for i in range(7):
        assert together[i] == pytest.approx(model.explain(X[i], n_permutations=16, seed=3), abs=1e-9)


def test_every_row_of_a_batch_adds_up_exactly_even_when_split_into_chunks(model, data):
    X, _ = data
    phi = model.explain_many(X[:25], n_permutations=8, seed=0, chunk_rows=300)  # forces several chunks
    assert phi.sum(axis=1) == pytest.approx(model.log_odds(X[:25]) - model.baseline_log_odds, abs=1e-8)


def test_more_feature_orders_give_nearly_the_same_explanation(model, data):
    X, _ = data
    few, many = model.explain_many(X[:20], n_permutations=32, seed=0), model.explain_many(X[:20], n_permutations=256, seed=1)
    assert np.abs(few - many).max() < 0.25  # sampling noise is small next to scores that span several log-odds
