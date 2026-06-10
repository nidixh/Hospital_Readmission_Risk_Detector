"""Build the scikit-learn preprocessing ColumnTransformer.

One shared preprocessor feeds all three models so they live in an identical
feature space (a fair comparison, and one artifact to serve).

Design choices worth defending:

- **Categorical missingness is a category.** We impute categoricals with a
  constant ``"Unknown"`` rather than the mode. For a column like
  ``medical_specialty`` (~half missing) the *fact* that it's missing is signal;
  mode-imputing would erase it.
- **Rare-category bucketing via ``min_frequency``.** OneHotEncoder folds
  categories below 1% frequency into a single "infrequent" bucket, which keeps
  dimensionality bounded and makes the encoder robust to rare/unseen values at
  serving time (``handle_unknown="infrequent_if_exist"``).
- **Dense output.** HistGradientBoosting requires dense input, so the encoder
  emits dense arrays; total one-hot width stays a few hundred columns.
- **Scaling.** Numerics are standardized — required by logistic regression and
  the MLP, harmless for the tree model.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_project.config import (
    DIAG_FEATURES,
    MEDICATION_FEATURES,
    NUMERIC_FEATURES,
    OTHER_CATEGORICAL_FEATURES,
    SERVICE_ID_FEATURES,
)
from ml_project.features import GroupICD9

# Categoricals that are NOT diagnosis codes (diag codes get grouped first).
NON_DIAG_CATEGORICAL: list[str] = (
    SERVICE_ID_FEATURES + MEDICATION_FEATURES + OTHER_CATEGORICAL_FEATURES
)


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for the full feature contract."""
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
            ),
        ]
    )

    diagnosis = Pipeline(
        steps=[
            ("group", GroupICD9()),
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, NON_DIAG_CATEGORICAL),
            ("diag", diagnosis, DIAG_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Output feature names of a fitted preprocessor (for coefficients/importance)."""
    return list(preprocessor.get_feature_names_out())
