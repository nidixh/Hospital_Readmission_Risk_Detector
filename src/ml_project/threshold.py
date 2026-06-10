"""Decision-threshold calibration.

A classifier outputs probabilities; turning them into a yes/no flag requires a
threshold. Defaulting to 0.5 is almost never right under class imbalance and
asymmetric costs. We offer two principled choices, both calibrated on the
**validation** set (never on test):

1. :func:`expected_cost_threshold` — minimize expected misclassification cost
   given the FN:FP cost ratio. This is the one we ship, because the business
   decision *is* a cost trade-off (a missed readmission costs far more than an
   unnecessary follow-up).
2. :func:`fbeta_threshold` — maximize F-beta (beta>1 favors recall). Reported
   alongside as a cost-agnostic sanity check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ThresholdResult:
    """Outcome of a threshold search."""

    threshold: float
    method: str
    score: float  # expected cost (lower=better) or F-beta (higher=better)


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Unique score values plus endpoints, sorted ascending."""
    uniq = np.unique(scores)
    # Include 0 and just-above-1 so "flag none" / "flag all" are reachable.
    return np.concatenate(([0.0], uniq, [1.0 + 1e-9]))


def expected_cost_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_fn: float,
    cost_fp: float,
) -> ThresholdResult:
    """Threshold minimizing ``cost_fn * #FN + cost_fp * #FP``.

    Ties are broken toward the lower threshold (more recall), consistent with
    FN being the costlier error.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    thresholds = _candidate_thresholds(scores)

    best_t, best_cost = 0.5, np.inf
    for t in thresholds:
        pred = (scores >= t).astype(int)
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        cost = cost_fn * fn + cost_fp * fp
        if cost < best_cost:
            best_cost, best_t = cost, float(t)
    return ThresholdResult(threshold=best_t, method="expected_cost", score=best_cost)


def fbeta_threshold(
    y_true: np.ndarray, scores: np.ndarray, beta: float
) -> ThresholdResult:
    """Threshold maximizing the F-beta score."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    thresholds = _candidate_thresholds(scores)
    b2 = beta * beta

    best_t, best_f = 0.5, -1.0
    for t in thresholds:
        pred = (scores >= t).astype(int)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        denom = (1 + b2) * tp + b2 * fn + fp
        f = ((1 + b2) * tp / denom) if denom > 0 else 0.0
        if f > best_f:
            best_f, best_t = f, float(t)
    return ThresholdResult(threshold=best_t, method=f"f{beta:g}", score=best_f)
