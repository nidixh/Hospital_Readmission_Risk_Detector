"""Tests for the leakage controls and target construction in data.py."""

from __future__ import annotations

from ml_project import config
from ml_project.data import build_dataset


def test_target_is_binary_early_readmission(raw_df):
    _, y = build_dataset(raw_df)
    assert set(y.unique()).issubset({0, 1})
    # ">30" and "NO" map to 0; only "<30" maps to 1.
    assert y.sum() >= 1


def test_expired_discharge_rows_removed(raw_df):
    X, _ = build_dataset(raw_df)
    # patient 200 had discharge_disposition_id == 11 (expired) -> dropped.
    # After build, IDs are gone, so assert via row count: 10 input rows,
    # minus 1 duplicate patient encounter, minus 1 expired = 8.
    assert len(X) == 8


def test_first_encounter_dedup_keeps_earliest(raw_df):
    # Patient 100 has encounters 9 (">30") and 5 ("<30"); earliest is 5 ("<30").
    X, y = build_dataset(raw_df)
    # The kept duplicate patient should contribute the "<30" (positive) label.
    # Exactly one positive comes from patient 100 + one from patient 300.
    assert y.sum() == 2


def test_id_and_high_missing_columns_excluded(raw_df):
    X, _ = build_dataset(raw_df)
    forbidden = set(config.ID_COLUMNS) | set(config.DROP_HIGH_MISSING)
    assert not forbidden & set(X.columns)
    assert list(X.columns) == config.FEATURE_COLUMNS


def test_service_ids_are_categorical(raw_df):
    X, _ = build_dataset(raw_df)
    for col in config.SERVICE_ID_FEATURES:
        assert X[col].dtype == "string" or X[col].dtype == object
