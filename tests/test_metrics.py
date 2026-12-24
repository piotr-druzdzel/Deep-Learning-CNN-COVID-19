from __future__ import annotations

import numpy as np
import pytest

from covid_cxr import metrics


def test_sensitivity_and_specificity_count_the_right_people() -> None:
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    called = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1]).astype(bool)

    assert metrics.sensitivity(truth, called) == pytest.approx(3 / 4)
    assert metrics.specificity(truth, called) == pytest.approx(4 / 6)


def test_auc_is_one_for_a_perfect_ranking_and_half_for_a_useless_one() -> None:
    truth = np.array([0, 0, 1, 1])

    assert metrics.auc(truth, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert metrics.auc(truth, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert np.isnan(metrics.auc(np.array([1, 1]), np.array([0.2, 0.9])))  # one class only


def test_a_perfect_score_on_forty_images_is_compatible_with_ninety_one_percent() -> None:
    low, high = metrics.wilson_interval(40, 40)

    assert low == pytest.approx(0.9124, abs=1e-4)
    assert high == pytest.approx(1.0)


@pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 10), (11, 10)])
def test_an_impossible_proportion_is_rejected(successes: int, trials: int) -> None:
    with pytest.raises(ValueError):
        metrics.wilson_interval(successes, trials)


def test_the_bootstrap_interval_is_reproducible_and_brackets_the_estimate() -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 300)
    scores = truth * 0.3 + rng.random(300)

    first = metrics.bootstrap_interval(truth, scores, metrics.auc, resamples=300, seed=1)
    again = metrics.bootstrap_interval(truth, scores, metrics.auc, resamples=300, seed=1)

    assert first == again
    assert first[0] < metrics.auc(truth, scores) < first[1]


def test_summary_reports_every_number_with_its_interval() -> None:
    truth = np.array([1] * 20 + [0] * 30)
    scores = np.concatenate([np.linspace(0.3, 0.9, 20), np.linspace(0.1, 0.7, 30)])

    result = metrics.summary(truth, scores)

    assert (result["n"], result["positives"], result["negatives"]) == (50, 20, 30)
    for key in ("accuracy", "sensitivity", "specificity", "auc"):
        low, high = result[f"{key}_ci"]  # type: ignore[misc]
        assert low <= result[key] <= high  # type: ignore[operator]


def test_summary_of_one_class_has_no_auc() -> None:
    result = metrics.summary(np.zeros(10), np.linspace(0, 1, 10))

    assert "auc" not in result
    assert "sensitivity" not in result
    assert result["specificity"] == pytest.approx(0.5)


def test_scoring_shuffled_predictions_against_ordered_labels_looks_like_chance() -> None:
    """A classic slip in evaluation: predictions in shuffled order, labels in file order.

    Keras shuffles the images of a directory iterator unless told not to. Scored against the
    labels in file order, even a perfect model then scores like a coin.
    """
    rng = np.random.default_rng(0)
    truth = np.array([1] * 29 + [0] * 234)  # 29 with COVID-19, 234 without
    perfect = truth.astype(float)

    assert metrics.sensitivity(truth, perfect >= 0.5) == 1.0
    found = [metrics.sensitivity(truth, rng.permutation(perfect) >= 0.5) for _ in range(500)]
    # With the order lost, the share "found" falls to the share of COVID-19 in the set: 11%.
    assert np.mean(found) == pytest.approx(29 / 263, abs=0.01)
