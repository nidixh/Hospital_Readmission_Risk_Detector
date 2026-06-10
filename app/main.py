"""FastAPI prediction service.

Endpoints:
- ``GET  /health``  — liveness + which model version is loaded.
- ``POST /predict`` — validated batch prediction; returns calibrated
  probability + the cost-based decision for each record.
- ``GET  /metrics`` — lightweight monitoring summary (throughput, latency,
  input drift). See ``app.monitoring``.

The artifact bundle is loaded once at startup (FastAPI lifespan) into
``app.state``; the decision threshold is the calibrated one from training,
never 0.5.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.landing import render_landing
from app.monitoring import PredictionMonitor
from app.schemas import (
    HealthResponse,
    PatientRecord,
    PredictRequest,
    PredictResponse,
    Prediction,
)
from ml_project.artifacts import artifacts_exist, load_artifacts
from ml_project.config import FEATURE_COLUMNS, settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model bundle and build the monitor once, at startup."""
    if artifacts_exist():
        bundle = load_artifacts()
        app.state.bundle = bundle
        app.state.monitor = PredictionMonitor(
            reference_profile=bundle.reference_profile,
            model_version=bundle.metadata.get("model_version", "unknown"),
            train_base_rate=float(bundle.metadata.get("train_base_rate", 0.0)),
            log_path=settings.prediction_log,
            window=settings.monitor_window,
            psi_threshold=settings.drift_psi_threshold,
        )
    else:
        app.state.bundle = None
        app.state.monitor = None
    yield


app = FastAPI(
    title="Hospital Readmission Risk API",
    description="Flags discharged diabetic patients at risk of 30-day readmission.",
    version="0.1.0",
    lifespan=lifespan,
)


def _predict_frame(bundle, records: list[PatientRecord]) -> tuple[np.ndarray, list[dict]]:
    """Vectorized inference for a batch; returns (probabilities, feature_dicts)."""
    feature_dicts = [r.to_feature_dict() for r in records]
    X = pd.DataFrame(feature_dicts, columns=FEATURE_COLUMNS)
    Xt = bundle.preprocessor.transform(X)
    proba = bundle.model.predict_proba(Xt)[:, 1]
    return proba, feature_dicts


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    """Human-friendly landing page with live model stats and a try-it form."""
    return render_landing(app.state.bundle)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    bundle = app.state.bundle
    return HealthResponse(
        status="ok",
        model_loaded=bundle is not None,
        model_version=bundle.metadata.get("model_version") if bundle else None,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    bundle = app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded.")

    start = time.perf_counter()
    proba, feature_dicts = _predict_frame(bundle, request.records)
    threshold = bundle.threshold
    decisions = proba >= threshold
    latency_ms = (time.perf_counter() - start) * 1000.0

    if app.state.monitor is not None:
        app.state.monitor.record(
            feature_dicts, proba.tolist(), decisions.tolist(), latency_ms
        )

    predictions = [
        Prediction(probability=float(p), decision=bool(d), threshold=float(threshold))
        for p, d in zip(proba, decisions)
    ]
    return PredictResponse(
        predictions=predictions, model_version=bundle.metadata.get("model_version", "unknown")
    )


@app.get("/metrics")
def metrics() -> dict:
    monitor = app.state.monitor
    if monitor is None:
        raise HTTPException(status_code=503, detail="Monitor not initialized.")
    return monitor.summary()
