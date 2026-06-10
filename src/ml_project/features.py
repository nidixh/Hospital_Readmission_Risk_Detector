"""Custom feature transformers.

The headline one is :class:`GroupICD9`, which collapses high-cardinality ICD-9
diagnosis codes (``diag_1/2/3``, hundreds of distinct values) into ~9 clinical
chapters. This is the standard grouping from Strack et al. (2014) and is the
key feature-engineering step that keeps one-hot dimensionality sane while
preserving clinically meaningful signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def map_icd9_to_group(code: object) -> float | str:
    """Map a single ICD-9 code (string/number) to a clinical chapter.

    Returns ``np.nan`` for missing/unparseable codes so a downstream imputer
    handles them uniformly with other categoricals.
    """
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return np.nan
    s = str(code).strip()
    if s in ("", "?", "nan"):
        return np.nan

    # V-codes (supplementary) and E-codes (external causes) -> Other.
    if s[0] in ("V", "v", "E", "e"):
        return "Other"

    try:
        num = float(s)
    except ValueError:
        return np.nan

    # Diabetes (250.xx) is singled out — it is the cohort-defining condition.
    if 250 <= num < 251:
        return "Diabetes"

    code_int = int(num)
    if 390 <= code_int <= 459 or code_int == 785:
        return "Circulatory"
    if 460 <= code_int <= 519 or code_int == 786:
        return "Respiratory"
    if 520 <= code_int <= 579 or code_int == 787:
        return "Digestive"
    if 800 <= code_int <= 999:
        return "Injury"
    if 710 <= code_int <= 739:
        return "Musculoskeletal"
    if 580 <= code_int <= 629 or code_int == 788:
        return "Genitourinary"
    if 140 <= code_int <= 239:
        return "Neoplasms"
    return "Other"


class GroupICD9(BaseEstimator, TransformerMixin):
    """Stateless transformer mapping ICD-9 diagnosis columns to clinical groups.

    Operates column-wise on the diagnosis columns it is given (via a
    ColumnTransformer slice). Output has the same shape; values are the group
    labels (or NaN), ready for imputation + one-hot encoding.
    """

    def fit(self, X, y=None):  # noqa: D102 - stateless
        self.feature_names_in_ = _column_names(X)
        return self

    def transform(self, X):  # noqa: D102
        df = _as_dataframe(X)
        # DataFrame.map (pandas >=2.1) applies element-wise.
        grouped = df.map(map_icd9_to_group)
        return grouped.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):  # noqa: D102
        names = input_features if input_features is not None else getattr(
            self, "feature_names_in_", None
        )
        return np.asarray(names, dtype=object)


def _column_names(X) -> list[str]:
    if isinstance(X, pd.DataFrame):
        return list(X.columns)
    n = X.shape[1] if hasattr(X, "shape") and len(X.shape) == 2 else 1
    return [f"diag_{i}" for i in range(n)]


def _as_dataframe(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X)
