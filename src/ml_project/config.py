"""Central configuration: paths, seeds, cost parameters, and the feature contract.

This module is the single source of truth for *which* columns exist and what
role each plays. Both the preprocessing pipeline and the FastAPI request schema
import these lists so they can never silently drift apart.

Settings are overridable via environment variables (prefix ``ML_``) or a ``.env``
file; see ``.env.example``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = .../End_To_End_ML_Project  (config.py is at src/ml_project/config.py)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime-tunable settings. Defaults are production-sane; override via env."""

    model_config = SettingsConfigDict(
        env_prefix="ML_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Reproducibility
    seed: int = 42

    # Cost-sensitive threshold calibration. Only the *ratio* matters.
    # A missed 30-day readmission (FN) is far costlier than an unnecessary
    # follow-up call (FP). Order-of-magnitude clinical economics: an avoidable
    # readmission runs ~$10-15k while a post-discharge intervention (nurse call,
    # med review) is ~$1k, so we default FN:FP = 10:1. Note this must clear the
    # class prior (~10:1 here) before the cost-optimal threshold favors recall
    # at all -- a deliberate, documented choice, not an arbitrary one.
    cost_fn: float = 10.0
    cost_fp: float = 1.0

    # F-beta for the recall-favoring alternative threshold (beta>1 favors recall).
    fbeta: float = 2.0

    # Monitoring
    monitor_window: int = 500
    drift_psi_threshold: float = 0.2
    prediction_log: str = "logs/predictions.jsonl"

    # MLflow
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "hospital-readmission"


settings = Settings()

# --- Paths -----------------------------------------------------------------
DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_FIGURES: Path = PROJECT_ROOT / "reports" / "figures"

RAW_CSV: Path = DATA_RAW / "diabetic_data.csv"

# UCI: "Diabetes 130-US hospitals for years 1999-2008" (dataset id 296).
# Canonical zip on the UCI ML repository mirror; contains
# dataset_diabetes/diabetic_data.csv and IDS_mapping.csv.
UCI_ZIP_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00296/dataset_diabetes.zip"
)

# --- Target ----------------------------------------------------------------
TARGET_RAW_COLUMN: str = "readmitted"
TARGET_COLUMN: str = "readmitted_within_30d"
# readmitted == "<30" -> 1 (early readmission, the costly event), else 0.
TARGET_POSITIVE_RAW_VALUE: str = "<30"

# --- Columns we never feed to the model ------------------------------------
# Identifiers: dropping patient_nbr also matters for de-duplication / leakage.
ID_COLUMNS: list[str] = ["encounter_id", "patient_nbr"]
# Dropped for excessive missingness (weight ~97% missing, payer_code ~40%).
DROP_HIGH_MISSING: list[str] = ["weight", "payer_code"]

# --- Feature contract ------------------------------------------------------
NUMERIC_FEATURES: list[str] = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

# ID-coded administrative columns are categorical, not ordinal numbers.
SERVICE_ID_FEATURES: list[str] = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

# Diagnosis codes (ICD-9) are high-cardinality; grouped into clinical chapters
# by the GroupICD9 transformer before one-hot encoding.
DIAG_FEATURES: list[str] = ["diag_1", "diag_2", "diag_3"]

# 23 drug columns with values like {No, Up, Down, Steady}. Mostly "No".
MEDICATION_FEATURES: list[str] = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

# Remaining low-cardinality categoricals.
OTHER_CATEGORICAL_FEATURES: list[str] = [
    "race",
    "gender",
    "age",
    "medical_specialty",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
]

# Everything categorical the model sees (diag columns are added post-grouping).
CATEGORICAL_FEATURES: list[str] = (
    SERVICE_ID_FEATURES + MEDICATION_FEATURES + OTHER_CATEGORICAL_FEATURES + DIAG_FEATURES
)

# Full ordered list of raw input columns the model consumes.
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Default for medication columns (the overwhelmingly common value) — lets API
# callers omit drugs the patient isn't on.
MEDICATION_DEFAULT: str = "No"
