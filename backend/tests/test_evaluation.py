"""Confusion matrix, accuracy, precision, recall (proposal step 7) and the Wilson interval."""

import pytest

from app.evaluation.metrics import evaluate, wilson_interval

# convention: positive class = AI (label 1)
Y_TRUE = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
Y_PRED = [1, 1, 1, 0, 0, 0, 0, 0, 1, 1]  # TP=3 FN=1 TN=4 FP=2


def test_confusion_matrix_counts():
    m = evaluate(Y_TRUE, Y_PRED)
    assert (m.true_positive, m.false_negative, m.true_negative, m.false_positive) == (3, 1, 4, 2)


def test_accuracy_precision_recall_f1():
    m = evaluate(Y_TRUE, Y_PRED)
    assert m.accuracy == pytest.approx(7 / 10)
    assert m.precision == pytest.approx(3 / 5)
    assert m.recall == pytest.approx(3 / 4)
    assert m.f1 == pytest.approx(2 * (3 / 5) * (3 / 4) / ((3 / 5) + (3 / 4)))


def test_precision_is_zero_when_nothing_predicted_positive():
    m = evaluate([1, 0], [0, 0])
    assert m.precision == 0.0 and m.recall == 0.0 and m.f1 == 0.0


def test_evaluate_rejects_length_mismatch_and_empty():
    with pytest.raises(ValueError):
        evaluate([1, 0], [1])
    with pytest.raises(ValueError):
        evaluate([], [])


def test_wilson_interval_brackets_the_proportion():
    low, high = wilson_interval(successes=70, n=100)
    assert low < 0.70 < high
    assert low == pytest.approx(0.6042, abs=1e-3)
    assert high == pytest.approx(0.7811, abs=1e-3)


def test_wilson_interval_stays_inside_unit_interval_at_extremes():
    low, high = wilson_interval(successes=10, n=10)
    assert 0.0 <= low <= high <= 1.0
    assert high == pytest.approx(1.0)


def test_evaluation_includes_accuracy_interval():
    m = evaluate(Y_TRUE, Y_PRED)
    assert m.accuracy_ci_low < m.accuracy < m.accuracy_ci_high
