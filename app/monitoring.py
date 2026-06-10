"""Lightweight, dependency-free prediction monitoring.

Why this exists: a deployed model degrades silently when the live input
distribution drifts from training. Rather than reach for a paid platform, we
log every prediction and expose a ``/metrics`` summary with:

- throughput and the live positive (flag) rate vs. the training base rate,
- request latency (p50/p95),
- per-feature **PSI** drift against the training reference profile, with
  features exceeding the PSI threshold flagged.

State is in-process (a rolling window) plus an append-only JSONL audit log;
nothing here needs a database. This is intentionally the "good enough" first
layer a real deployment starts with.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml_project.drift import compute_feature_psi


class PredictionMonitor:
    """Thread-safe rolling monitor over recent predictions."""

    def __init__(
        self,
        reference_profile: dict,
        model_version: str,
        train_base_rate: float,
        log_path: str | Path,
        window: int,
        psi_threshold: float,
    ):
        self._profile = reference_profile
        self._model_version = model_version
        self._train_base_rate = train_base_rate
        self._log_path = Path(log_path)
        self._psi_threshold = psi_threshold
        self._lock = threading.Lock()

        self._inputs: deque[dict] = deque(maxlen=window)
        self._latencies: deque[float] = deque(maxlen=window)
        self._total = 0
        self._positive = 0
        self._last_request_at: datetime | None = None

        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        feature_dicts: list[dict],
        probabilities: list[float],
        decisions: list[bool],
        latency_ms: float,
    ) -> None:
        """Update rolling state and append an audit record per prediction."""
        now = datetime.now(timezone.utc)
        with self._lock:
            self._last_request_at = now
            self._latencies.append(latency_ms)
            for feats, prob, dec in zip(feature_dicts, probabilities, decisions):
                self._inputs.append(feats)
                self._total += 1
                self._positive += int(dec)
            self._append_log(now, feature_dicts, probabilities, decisions, latency_ms)

    def _append_log(self, now, feature_dicts, probabilities, decisions, latency_ms) -> None:
        with self._log_path.open("a", encoding="utf-8") as fh:
            for feats, prob, dec in zip(feature_dicts, probabilities, decisions):
                fh.write(
                    json.dumps(
                        {
                            "ts": now.isoformat(),
                            "model_version": self._model_version,
                            "probability": round(float(prob), 6),
                            "decision": bool(dec),
                            "latency_ms": round(float(latency_ms), 3),
                            "features": feats,
                        }
                    )
                    + "\n"
                )

    def summary(self) -> dict:
        """Return the current monitoring snapshot for the /metrics endpoint."""
        with self._lock:
            total = self._total
            positive = self._positive
            latencies = list(self._latencies)
            inputs = list(self._inputs)
            last_at = self._last_request_at

        psi = self._feature_psi(inputs)
        drifted = {k: v for k, v in psi.items() if v > self._psi_threshold}
        return {
            "model_version": self._model_version,
            "total_predictions": total,
            "window_size": len(inputs),
            "positive_rate": (positive / total) if total else 0.0,
            "train_base_rate": self._train_base_rate,
            "latency_ms": {
                "p50": _percentile(latencies, 50),
                "p95": _percentile(latencies, 95),
            },
            "psi_threshold": self._psi_threshold,
            "drift": {
                "feature_psi": {k: round(v, 4) for k, v in psi.items()},
                "drifted_features": sorted(drifted),
                "n_drifted": len(drifted),
            },
            "last_request_at": last_at.isoformat() if last_at else None,
        }

    def _feature_psi(self, inputs: list[dict]) -> dict[str, float]:
        # PSI needs a reasonable sample; below this it is too noisy to report.
        if len(inputs) < 20:
            return {}
        return compute_feature_psi(self._profile, pd.DataFrame(inputs))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(values, q)), 3)
