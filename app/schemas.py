"""Pydantic request/response schemas for the prediction API.

The request mirrors the raw feature contract from ``ml_project.config`` so the
service validates exactly what the model was trained on. Constraints (numeric
``>= 0``, medication change as a 4-value enum) plus a worked ``example`` make
the OpenAPI docs at ``/docs`` self-explanatory and try-it-out ready.

The 23 medication columns default to ``"No"`` so callers can omit drugs a
patient is not on — the common case.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, NonNegativeInt

from ml_project.config import FEATURE_COLUMNS, MEDICATION_DEFAULT, MEDICATION_FEATURES

# Medication columns take one of these four values in the source data.
MedChange = Literal["No", "Up", "Down", "Steady"]


class PatientRecord(BaseModel):
    """One discharged-patient encounter, in raw (pre-preprocessing) form."""

    # --- Numerics (counts; non-negative) ---
    time_in_hospital: NonNegativeInt
    num_lab_procedures: NonNegativeInt
    num_procedures: NonNegativeInt
    num_medications: NonNegativeInt
    number_outpatient: NonNegativeInt
    number_emergency: NonNegativeInt
    number_inpatient: NonNegativeInt
    number_diagnoses: NonNegativeInt

    # --- Administrative IDs (categorical codes, sent as strings) ---
    admission_type_id: str = "1"
    discharge_disposition_id: str = "1"
    admission_source_id: str = "7"

    # --- Demographics / clinical categoricals ---
    race: str = "Caucasian"
    gender: str = "Female"
    age: str = "[70-80)"
    medical_specialty: str = "Unknown"
    max_glu_serum: str = "None"
    A1Cresult: str = "None"
    change: str = "No"
    diabetesMed: str = "Yes"

    # --- Diagnoses (ICD-9 codes; grouped server-side) ---
    diag_1: str = "428"
    diag_2: str = "427"
    diag_3: str = "250"

    # --- Medications (default "No"; see MEDICATION_FEATURES) ---
    metformin: MedChange = MEDICATION_DEFAULT
    repaglinide: MedChange = MEDICATION_DEFAULT
    nateglinide: MedChange = MEDICATION_DEFAULT
    chlorpropamide: MedChange = MEDICATION_DEFAULT
    glimepiride: MedChange = MEDICATION_DEFAULT
    acetohexamide: MedChange = MEDICATION_DEFAULT
    glipizide: MedChange = MEDICATION_DEFAULT
    glyburide: MedChange = MEDICATION_DEFAULT
    tolbutamide: MedChange = MEDICATION_DEFAULT
    pioglitazone: MedChange = MEDICATION_DEFAULT
    rosiglitazone: MedChange = MEDICATION_DEFAULT
    acarbose: MedChange = MEDICATION_DEFAULT
    miglitol: MedChange = MEDICATION_DEFAULT
    troglitazone: MedChange = MEDICATION_DEFAULT
    tolazamide: MedChange = MEDICATION_DEFAULT
    examide: MedChange = MEDICATION_DEFAULT
    citoglipton: MedChange = MEDICATION_DEFAULT
    insulin: MedChange = "Up"
    # Hyphenated source columns need explicit aliases (not valid identifiers).
    glyburide_metformin: MedChange = Field(MEDICATION_DEFAULT, alias="glyburide-metformin")
    glipizide_metformin: MedChange = Field(MEDICATION_DEFAULT, alias="glipizide-metformin")
    glimepiride_pioglitazone: MedChange = Field(
        MEDICATION_DEFAULT, alias="glimepiride-pioglitazone"
    )
    metformin_rosiglitazone: MedChange = Field(
        MEDICATION_DEFAULT, alias="metformin-rosiglitazone"
    )
    metformin_pioglitazone: MedChange = Field(
        MEDICATION_DEFAULT, alias="metformin-pioglitazone"
    )

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "time_in_hospital": 4,
                "num_lab_procedures": 45,
                "num_procedures": 1,
                "num_medications": 18,
                "number_outpatient": 0,
                "number_emergency": 0,
                "number_inpatient": 1,
                "number_diagnoses": 9,
                "admission_type_id": "1",
                "discharge_disposition_id": "1",
                "admission_source_id": "7",
                "race": "Caucasian",
                "gender": "Female",
                "age": "[70-80)",
                "medical_specialty": "InternalMedicine",
                "max_glu_serum": "None",
                "A1Cresult": "None",
                "change": "Ch",
                "diabetesMed": "Yes",
                "diag_1": "428",
                "diag_2": "427",
                "diag_3": "250",
                "insulin": "Up",
            }
        },
    }

    def to_feature_dict(self) -> dict:
        """Return a dict keyed by the raw source column names (incl. hyphens)."""
        # by_alias=True restores hyphenated medication column names.
        data = self.model_dump(by_alias=True)
        return {col: data[col] for col in FEATURE_COLUMNS}


class PredictRequest(BaseModel):
    """A batch of one or more patient records."""

    records: list[PatientRecord] = Field(..., min_length=1)


class Prediction(BaseModel):
    """Model output for a single record."""

    probability: float = Field(..., ge=0.0, le=1.0, description="P(readmit <30d)")
    decision: bool = Field(..., description="True = flag for intervention")
    threshold: float = Field(..., description="Calibrated decision threshold applied")


class PredictResponse(BaseModel):
    # "model_*" fields are intentional domain names, not pydantic config.
    model_config = {"protected_namespaces": ()}

    predictions: list[Prediction]
    model_version: str


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    model_version: str | None = None


# Sanity check at import: every medication column has a field/alias on the model.
assert set(MEDICATION_FEATURES).issubset(
    {f.alias or n for n, f in PatientRecord.model_fields.items()}
)
