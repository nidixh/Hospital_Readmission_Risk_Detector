"""Tests for the FastAPI prediction service using the loaded model bundle.

These run against the committed artifacts, so they double as a smoke test that
the saved preprocessor + model + threshold deserialize and serve correctly.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

# A minimal valid record: required numerics present, everything else defaulted.
VALID_RECORD = {
    "time_in_hospital": 4,
    "num_lab_procedures": 45,
    "num_procedures": 1,
    "num_medications": 18,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 1,
    "number_diagnoses": 9,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # triggers lifespan -> loads artifacts
        yield c


def test_index_landing_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "readmission risk" in resp.text.lower()
    assert "Try a prediction" in resp.text


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_predict_single_valid(client):
    resp = client.post("/predict", json={"records": [VALID_RECORD]})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 1
    pred = body["predictions"][0]
    assert 0.0 <= pred["probability"] <= 1.0
    assert isinstance(pred["decision"], bool)
    # Decision must follow the calibrated threshold, not 0.5.
    assert pred["decision"] == (pred["probability"] >= pred["threshold"])
    assert body["model_version"]


def test_predict_batch(client):
    resp = client.post("/predict", json={"records": [VALID_RECORD, VALID_RECORD]})
    assert resp.status_code == 200
    assert len(resp.json()["predictions"]) == 2


def test_predict_rejects_negative_count(client):
    bad = {**VALID_RECORD, "time_in_hospital": -1}
    resp = client.post("/predict", json={"records": [bad]})
    assert resp.status_code == 422


def test_predict_rejects_bad_medication_enum(client):
    bad = {**VALID_RECORD, "insulin": "Maybe"}
    resp = client.post("/predict", json={"records": [bad]})
    assert resp.status_code == 422


def test_predict_rejects_empty_batch(client):
    resp = client.post("/predict", json={"records": []})
    assert resp.status_code == 422


def test_metrics_after_prediction(client):
    client.post("/predict", json={"records": [VALID_RECORD]})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_predictions"] >= 1
    assert "latency_ms" in body
    assert "drift" in body and "feature_psi" in body["drift"]
    assert "positive_rate" in body
