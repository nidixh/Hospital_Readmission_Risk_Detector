"""scikit-learn model factories.

Two baselines on the shared preprocessed feature matrix:

- **Logistic Regression** — the interpretable linear baseline. ``class_weight=
  "balanced"`` handles the ~11% imbalance by up-weighting the positive class.
- **HistGradientBoostingClassifier** — fast gradient-boosted trees, the model
  expected to win on tabular data. In sklearn 1.4 it has no ``class_weight``
  argument, so imbalance is handled with per-sample weights at fit time (see
  :func:`balanced_sample_weight`).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight


def build_logreg(seed: int) -> LogisticRegression:
    """Interpretable linear baseline with balanced class weights."""
    return LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    )


def build_hist_gbm(seed: int) -> HistGradientBoostingClassifier:
    """Gradient-boosted trees; imbalance handled via sample_weight at fit time."""
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    """Per-sample weights that balance the classes (for models lacking class_weight)."""
    return compute_sample_weight(class_weight="balanced", y=y)
