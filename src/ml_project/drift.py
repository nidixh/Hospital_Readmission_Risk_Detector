"""Input-drift math: reference profiles and Population Stability Index (PSI).

PSI is a cheap, well-understood drift indicator. Rule of thumb:
``PSI < 0.1`` no real shift, ``0.1-0.2`` moderate, ``> 0.2`` significant.

The reference profile is built once from the **training** features and saved as
an artifact. At serving time we compare a rolling window of live requests
against it. The math lives here (not in the serving app) so training can build
the profile without importing FastAPI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_project.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

_EPS = 1e-6  # smoothing so empty bins never produce log(0)
_N_BINS = 10


def build_reference_profile(X: pd.DataFrame) -> dict:
    """Summarize the training distribution of each feature for later PSI checks."""
    numeric: dict[str, dict] = {}
    for col in NUMERIC_FEATURES:
        if col not in X.columns:
            continue
        values = pd.to_numeric(X[col], errors="coerce").dropna().to_numpy()
        # Quantile bin edges; dedupe to handle low-variance columns.
        edges = np.unique(np.quantile(values, np.linspace(0, 1, _N_BINS + 1)))
        if len(edges) < 2:
            edges = np.array([values.min(), values.max() + 1.0])
        counts, _ = np.histogram(values, bins=edges)
        props = (counts + _EPS) / (counts.sum() + _EPS * len(counts))
        numeric[col] = {"edges": edges.tolist(), "props": props.tolist()}

    categorical: dict[str, dict] = {}
    for col in CATEGORICAL_FEATURES:
        if col not in X.columns:
            continue
        freq = X[col].astype("string").fillna("Unknown").value_counts(normalize=True)
        categorical[col] = freq.to_dict()

    return {"numeric": numeric, "categorical": categorical}


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(expected, _EPS, None)
    actual = np.clip(actual, _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(ref: dict, values: np.ndarray) -> float:
    """PSI for one numeric feature against its reference bin proportions."""
    edges = np.asarray(ref["edges"], dtype=float)
    expected = np.asarray(ref["props"], dtype=float)
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return 0.0
    counts, _ = np.histogram(values, bins=edges)
    actual = (counts + _EPS) / (counts.sum() + _EPS * len(counts))
    return _psi(expected, actual)


def categorical_psi(ref_props: dict, values: pd.Series) -> float:
    """PSI for one categorical feature; unseen categories fold into '__other__'."""
    values = values.astype("string").fillna("Unknown")
    known = set(ref_props)
    actual_counts = values.apply(lambda v: v if v in known else "__other__").value_counts()
    total = float(actual_counts.sum()) or 1.0

    categories = sorted(known | {"__other__"})
    expected = np.array([ref_props.get(c, _EPS) for c in categories], dtype=float)
    expected = expected / expected.sum()
    actual = np.array([actual_counts.get(c, 0) / total for c in categories], dtype=float)
    return _psi(expected, actual)


def compute_feature_psi(profile: dict, df: pd.DataFrame) -> dict[str, float]:
    """PSI per feature for a window of live requests vs. the reference profile."""
    out: dict[str, float] = {}
    for col, ref in profile.get("numeric", {}).items():
        if col in df.columns:
            out[col] = numeric_psi(ref, pd.to_numeric(df[col], errors="coerce").to_numpy())
    for col, ref_props in profile.get("categorical", {}).items():
        if col in df.columns:
            out[col] = categorical_psi(ref_props, df[col])
    return out
