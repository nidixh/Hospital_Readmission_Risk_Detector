"""Save and load the serving bundle.

The bundle is everything the API needs to turn a raw patient record into a
calibrated decision, plus the metadata to make predictions auditable:

- ``preprocessor.joblib`` — fitted ColumnTransformer
- ``model.joblib``        — the production (calibrated) classifier
- ``threshold.json``      — the shipped decision threshold + how it was chosen
- ``reference_profile.json`` — training feature distribution, for drift checks
- ``metadata.json``       — model version, train time, metrics, feature count
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from ml_project.config import MODELS_DIR

PREPROCESSOR_FILE = "preprocessor.joblib"
MODEL_FILE = "model.joblib"
THRESHOLD_FILE = "threshold.json"
PROFILE_FILE = "reference_profile.json"
METADATA_FILE = "metadata.json"


@dataclass
class LoadedArtifacts:
    """In-memory serving bundle."""

    preprocessor: Any
    model: Any
    threshold: float
    threshold_info: dict
    reference_profile: dict
    metadata: dict


def save_artifacts(
    preprocessor: Any,
    model: Any,
    threshold_info: dict,
    reference_profile: dict,
    metadata: dict,
    out_dir: Path = MODELS_DIR,
) -> None:
    """Persist the full bundle to ``out_dir`` (created if needed)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out_dir / PREPROCESSOR_FILE)
    joblib.dump(model, out_dir / MODEL_FILE)
    _write_json(out_dir / THRESHOLD_FILE, threshold_info)
    _write_json(out_dir / PROFILE_FILE, reference_profile)
    _write_json(out_dir / METADATA_FILE, metadata)


def load_artifacts(in_dir: Path = MODELS_DIR) -> LoadedArtifacts:
    """Load the bundle saved by :func:`save_artifacts`."""
    in_dir = Path(in_dir)
    threshold_info = _read_json(in_dir / THRESHOLD_FILE)
    return LoadedArtifacts(
        preprocessor=joblib.load(in_dir / PREPROCESSOR_FILE),
        model=joblib.load(in_dir / MODEL_FILE),
        threshold=float(threshold_info["threshold"]),
        threshold_info=threshold_info,
        reference_profile=_read_json(in_dir / PROFILE_FILE),
        metadata=_read_json(in_dir / METADATA_FILE),
    )


def artifacts_exist(in_dir: Path = MODELS_DIR) -> bool:
    """True if every required artifact file is present."""
    in_dir = Path(in_dir)
    return all(
        (in_dir / f).exists()
        for f in (PREPROCESSOR_FILE, MODEL_FILE, THRESHOLD_FILE, PROFILE_FILE, METADATA_FILE)
    )


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
