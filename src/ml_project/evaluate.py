"""Evaluation metrics and diagnostic plots.

Metric choices are driven by the imbalance (~11% positive) and the cost
asymmetry:

- **Average precision (PR-AUC)** is the *primary* metric — under heavy imbalance
  it reflects positive-class performance far better than accuracy or even
  ROC-AUC.
- **ROC-AUC** reported as a threshold-free ranking summary.
- **Recall @ fixed precision** answers the operational question directly.
- **F-beta (beta=2)** and the full **confusion matrix** are reported *at the
  calibrated threshold*, not 0.5.
- **Brier score + reliability curve** quantify probability calibration, which
  must be trustworthy for the cost-based threshold to be meaningful.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CI-safe
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_precision(y_true, scores, min_precision: float = 0.3) -> float:
    """Best achievable recall while holding precision >= ``min_precision``."""
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = precision >= min_precision
    return float(np.max(recall[ok])) if ok.any() else 0.0


def compute_metrics(
    y_true, scores, threshold: float, beta: float = 2.0, min_precision: float = 0.3
) -> dict:
    """Return the full metric bundle for a model at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "fbeta": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        f"recall_at_precision_{min_precision:g}": recall_at_precision(
            y_true, scores, min_precision
        ),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
    }


# --- Plots -----------------------------------------------------------------
def plot_roc(y_true, scores, out: Path, title: str = "ROC curve") -> Path:
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend(loc="lower right")
    return _save(fig, out)


def plot_pr(y_true, scores, out: Path, title: str = "Precision-Recall curve") -> Path:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    base = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, label=f"AP = {ap:.3f}")
    ax.axhline(base, ls="--", color="gray", alpha=0.6, label=f"baseline = {base:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title=title)
    ax.legend(loc="upper right")
    return _save(fig, out)


def plot_confusion(y_true, scores, threshold: float, out: Path) -> Path:
    pred = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["No", "<30d"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix @ threshold={threshold:.3f}")
    return _save(fig, out)


def plot_calibration(y_true, scores, out: Path, title: str = "Reliability curve") -> Path:
    frac_pos, mean_pred = calibration_curve(y_true, scores, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(mean_pred, frac_pos, "o-", label="model")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="perfectly calibrated")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed frequency", title=title)
    ax.legend(loc="upper left")
    return _save(fig, out)


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    """Re-evaluate the saved bundle on the held-out test set (no retraining).

    Loads the committed artifacts, rebuilds the same stratified test split,
    scores it with the saved calibrated model at the shipped threshold, prints
    the metric bundle, and regenerates the test diagnostic plots.
    """
    import json

    from ml_project import config
    from ml_project.artifacts import load_artifacts
    from ml_project.data import build_dataset, split_dataset

    bundle = load_artifacts()
    X, y = build_dataset()
    (X_te, y_te) = split_dataset(X, y)["test"]
    Xte = bundle.preprocessor.transform(X_te)
    scores = bundle.model.predict_proba(Xte)[:, 1]

    metrics = compute_metrics(
        y_te.to_numpy(), scores, bundle.threshold, beta=config.settings.fbeta
    )
    fig_dir = config.REPORTS_FIGURES
    plot_roc(y_te, scores, fig_dir / "test_roc.png")
    plot_pr(y_te, scores, fig_dir / "test_pr.png")
    plot_confusion(y_te, scores, bundle.threshold, fig_dir / "test_confusion.png")
    plot_calibration(y_te, scores, fig_dir / "test_calibration.png")

    print(f"[evaluate] model={bundle.metadata.get('production_model')} "
          f"version={bundle.metadata.get('model_version')}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
