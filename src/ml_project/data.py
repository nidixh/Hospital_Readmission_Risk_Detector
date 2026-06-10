"""Load and clean the raw dataset, with explicit leakage controls.

The two non-obvious, interview-defensible decisions live here:

1. **First-encounter de-duplication.** A patient can appear in multiple
   encounters. Letting the same patient land in both train and test leaks
   information and inflates scores. We keep only each patient's *first*
   encounter (earliest ``encounter_id``).

2. **Removing expired / hospice discharges.** A patient who died or was
   discharged to hospice cannot be readmitted, so those rows are not valid
   negatives — keeping them would teach the model a spurious signal. We drop
   ``discharge_disposition_id`` codes for expired/hospice.

The binary target is ``readmitted == "<30"`` (early, costly readmission) vs.
everything else (``">30"`` and ``"NO"``).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ml_project.config import (
    DROP_HIGH_MISSING,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    RAW_CSV,
    SERVICE_ID_FEATURES,
    TARGET_COLUMN,
    TARGET_POSITIVE_RAW_VALUE,
    TARGET_RAW_COLUMN,
    settings,
)

# discharge_disposition_id codes meaning expired or hospice — invalid for a
# readmission outcome. (11 expired; 13/14 hospice; 19/20/21 expired-hospice.)
_EXPIRED_OR_HOSPICE_DISCHARGE = {11, 13, 14, 19, 20, 21}


def load_raw_dataframe() -> pd.DataFrame:
    """Read the raw CSV, treating the dataset's ``?`` sentinel as missing."""
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"{RAW_CSV} not found. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(RAW_CSV, na_values="?", low_memory=False)


def build_dataset(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Apply leakage controls and return ``(X, y)``.

    Args:
        df: Optional pre-loaded raw frame (used by tests); otherwise loaded
            from disk.

    Returns:
        X: Feature frame restricted to ``FEATURE_COLUMNS`` (NaNs preserved for
            the preprocessing pipeline to impute).
        y: Binary target Series (1 = readmitted within 30 days).
    """
    if df is None:
        df = load_raw_dataframe()
    df = df.copy()

    # 1. Drop encounters with an expired / hospice discharge disposition.
    # Coerce to numeric first so the filter is robust whether the column
    # arrives as int (real CSV) or string.
    if "discharge_disposition_id" in df.columns:
        codes = pd.to_numeric(df["discharge_disposition_id"], errors="coerce")
        df = df[~codes.isin(_EXPIRED_OR_HOSPICE_DISCHARGE)]

    # 2. First-encounter-per-patient de-duplication (earliest encounter_id).
    if {"encounter_id", "patient_nbr"}.issubset(df.columns):
        df = df.sort_values("encounter_id").drop_duplicates(
            subset="patient_nbr", keep="first"
        )

    # 3. Binary target.
    y = (df[TARGET_RAW_COLUMN] == TARGET_POSITIVE_RAW_VALUE).astype(int)
    y.name = TARGET_COLUMN

    # 4. Service-id columns are categorical codes, not ordinal numbers.
    for col in SERVICE_ID_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("string")

    # 5. Restrict to the agreed feature contract (drops IDs + high-missing cols).
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise KeyError(f"Expected feature columns absent from data: {sorted(missing)}")
    X = df[FEATURE_COLUMNS].reset_index(drop=True)
    y = y.reset_index(drop=True)

    # Sanity: the columns we deliberately exclude must not have leaked in.
    assert not (set(ID_COLUMNS) | set(DROP_HIGH_MISSING)) & set(X.columns)
    return X, y


def split_dataset(
    X: pd.DataFrame, y: pd.Series
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Stratified 60/20/20 train/val/test split with a fixed seed.

    val is used for threshold calibration, model selection, and NN early
    stopping; test is held out for the single final evaluation.
    """
    seed = settings.seed
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    return {
        "train": (X_train.reset_index(drop=True), y_train.reset_index(drop=True)),
        "val": (X_val.reset_index(drop=True), y_val.reset_index(drop=True)),
        "test": (X_test.reset_index(drop=True), y_test.reset_index(drop=True)),
    }
