"""Tests for the preprocessing pipeline and ICD-9 grouping."""

from __future__ import annotations

import numpy as np

from ml_project.data import build_dataset
from ml_project.features import map_icd9_to_group
from ml_project.preprocessing import build_preprocessor


def test_icd9_grouping_known_codes():
    assert map_icd9_to_group("250.83") == "Diabetes"
    assert map_icd9_to_group("410") == "Circulatory"     # myocardial infarction
    assert map_icd9_to_group("486") == "Respiratory"     # pneumonia
    assert map_icd9_to_group("V45") == "Other"           # V-code
    assert map_icd9_to_group("E885") == "Other"          # E-code
    assert np.isnan(map_icd9_to_group(np.nan))
    assert np.isnan(map_icd9_to_group("?"))


def test_preprocessor_fit_transform_no_nan(raw_df):
    X, _ = build_dataset(raw_df)
    pre = build_preprocessor()
    out = pre.fit_transform(X)
    assert out.ndim == 2
    assert out.shape[0] == len(X)
    assert not np.isnan(out).any()  # imputation must remove all NaNs


def test_preprocessor_handles_unseen_category(raw_df):
    X, _ = build_dataset(raw_df)
    pre = build_preprocessor().fit(X)
    unseen = X.copy()
    unseen.loc[0, "race"] = "Martian"          # never seen in fit
    unseen.loc[0, "diag_1"] = "999.99"          # injury group, still fine
    out = pre.transform(unseen)                 # must not raise
    assert out.shape[1] == pre.transform(X).shape[1]


def test_preprocessor_is_deterministic(raw_df):
    X, _ = build_dataset(raw_df)
    a = build_preprocessor().fit_transform(X)
    b = build_preprocessor().fit_transform(X)
    np.testing.assert_array_equal(a, b)


def test_feature_names_match_width(raw_df):
    X, _ = build_dataset(raw_df)
    pre = build_preprocessor().fit(X)
    names = pre.get_feature_names_out()
    assert len(names) == pre.transform(X).shape[1]
