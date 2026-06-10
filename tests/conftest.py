"""Shared pytest fixtures: a tiny synthetic frame shaped like the raw CSV.

Tests must not depend on the multi-MB UCI download, so we synthesize a frame
with exactly the columns the pipeline expects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_project import config


def _base_row(i: int) -> dict:
    """One synthetic raw-CSV-shaped record with sane per-column values."""
    row: dict[str, object] = {
        "encounter_id": i,
        "patient_nbr": i,
        "readmitted": "NO",
        "discharge_disposition_id": "1",
        "admission_type_id": "1",
        "admission_source_id": "7",
        "weight": np.nan,        # high-missing column (dropped)
        "payer_code": np.nan,    # high-missing column (dropped)
    }
    for j, col in enumerate(config.NUMERIC_FEATURES):
        row[col] = float(j + 1)
    for col in config.MEDICATION_FEATURES:
        row[col] = "No"
    for col in config.DIAG_FEATURES:
        row[col] = "250.83"  # diabetes ICD-9
    row["race"] = "Caucasian"
    row["gender"] = "Female"
    row["age"] = "[70-80)"
    row["medical_specialty"] = "InternalMedicine"
    row["max_glu_serum"] = "None"
    row["A1Cresult"] = "None"
    row["change"] = "No"
    row["diabetesMed"] = "Yes"
    return row


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """A small raw-like frame exercising dedup, expired-discharge, and targets."""
    rows = [_base_row(i) for i in range(10)]

    # Duplicate patient: two encounters for patient_nbr=100. Earliest is enc 5.
    rows[0].update({"encounter_id": 9, "patient_nbr": 100, "readmitted": ">30"})
    rows[1].update({"encounter_id": 5, "patient_nbr": 100, "readmitted": "<30"})

    # Expired discharge (code 11) -> must be removed entirely.
    rows[2].update({"discharge_disposition_id": "11", "patient_nbr": 200})

    # A clear early-readmission positive.
    rows[3].update({"readmitted": "<30", "patient_nbr": 300})

    return pd.DataFrame(rows)
