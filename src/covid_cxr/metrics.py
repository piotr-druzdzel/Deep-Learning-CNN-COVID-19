"""Scores with the uncertainty that a small test set leaves."""

from __future__ import annotations

from collections.abc import Callable
from statistics import NormalDist

import numpy as np
from sklearn.metrics import roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def sensitivity(truth: np.ndarray, called: np.ndarray) -> float:
    """Share of the sick that the model calls sick."""
    sick = truth.astype(bool)
    return float(called[sick].mean()) if sick.any() else float("nan")


def specificity(truth: np.ndarray, called: np.ndarray) -> float:
    """Share of the healthy that the model calls healthy."""
    healthy = ~truth.astype(bool)
    return float((~called[healthy].astype(bool)).mean()) if healthy.any() else float("nan")


def auc(truth: np.ndarray, scores: np.ndarray) -> float:
    """Chance that a random sick patient scores higher than a random healthy one."""
    if len(np.unique(truth)) < 2:
        return float("nan")
    return float(roc_auc_score(truth, scores))


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval of a proportion (Wilson score). Stays inside 0..1 at the extremes."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    share = successes / trials
    centre = (share + z * z / (2 * trials)) / (1 + z * z / trials)
    half = (
        z * np.sqrt(share * (1 - share) / trials + z * z / (4 * trials**2)) / (1 + z * z / trials)
    )
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def bootstrap_interval(
    truth: np.ndarray,
    scores: np.ndarray,
    metric: Metric,
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile interval of ``metric`` when the test images are redrawn with replacement."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        chosen = rng.integers(0, len(truth), len(truth))
        value = metric(truth[chosen], scores[chosen])
        if not np.isnan(value):
            values.append(value)
    low, high = np.quantile(values, [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(low), float(high)


def summary(
    truth: np.ndarray, scores: np.ndarray, *, threshold: float = 0.5, seed: int = 0
) -> dict[str, float | int | list[float]]:
    """Accuracy, sensitivity, specificity and AUC with 95% intervals, ready for JSON."""
    truth = np.asarray(truth).astype(bool)
    scores = np.asarray(scores, dtype=float)
    called = scores >= threshold
    positives, negatives = int(truth.sum()), int((~truth).sum())
    result: dict[str, float | int | list[float]] = {
        "n": len(truth),
        "positives": positives,
        "negatives": negatives,
        "threshold": threshold,
        "accuracy": float((called == truth).mean()),
        "accuracy_ci": list(wilson_interval(int((called == truth).sum()), len(truth))),
    }
    if positives:
        result["sensitivity"] = sensitivity(truth, called)
        result["sensitivity_ci"] = list(wilson_interval(int(called[truth].sum()), positives))
    if negatives:
        result["specificity"] = specificity(truth, called)
        result["specificity_ci"] = list(wilson_interval(int((~called[~truth]).sum()), negatives))
    if positives and negatives:
        result["auc"] = auc(truth, scores)
        result["auc_ci"] = list(bootstrap_interval(truth, scores, auc, seed=seed))
        result["balanced_accuracy"] = (sensitivity(truth, called) + specificity(truth, called)) / 2
    return result
