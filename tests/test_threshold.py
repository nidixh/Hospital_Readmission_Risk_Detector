"""Tests for cost-based and F-beta threshold selection."""

from __future__ import annotations

import numpy as np

from ml_project.threshold import expected_cost_threshold, fbeta_threshold


def test_cost_threshold_prefers_recall_when_fn_expensive():
    # Perfectly separable scores: positives score high, negatives low.
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    res = expected_cost_threshold(y, s, cost_fn=10.0, cost_fp=1.0)
    # A threshold between 0.3 and 0.7 achieves zero cost.
    assert 0.3 < res.threshold <= 0.7
    assert res.score == 0.0


def test_cost_threshold_lowers_with_higher_fn_cost():
    # Overlapping scores force a trade-off; higher FN cost -> lower threshold.
    rng = np.random.default_rng(0)
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([rng.normal(0.4, 0.15, 50), rng.normal(0.6, 0.15, 50)])
    s = np.clip(s, 0, 1)
    cheap_fn = expected_cost_threshold(y, s, cost_fn=1.0, cost_fp=1.0).threshold
    pricey_fn = expected_cost_threshold(y, s, cost_fn=20.0, cost_fp=1.0).threshold
    assert pricey_fn <= cheap_fn


def test_fbeta_threshold_separable_is_perfect():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    res = fbeta_threshold(y, s, beta=2.0)
    assert res.score == 1.0
    assert 0.2 < res.threshold <= 0.8


def test_fbeta_beta_label():
    y = np.array([0, 1])
    s = np.array([0.2, 0.8])
    assert fbeta_threshold(y, s, beta=2.0).method == "f2"
