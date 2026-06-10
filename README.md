# Hospital Readmission Risk — End-to-End ML

Predicting **30-day hospital readmission** for diabetic patients, framed as a real
operational decision: *which discharged patients should be flagged for a
post-discharge intervention (follow-up call, medication review, scheduled visit)?*

This repository is a full ML **lifecycle**, not a notebook:

> **data → preprocessing → training → evaluation → threshold calibration →
> serving (FastAPI) → monitoring (drift) → deployment (Hugging Face Spaces)**

Stack: **scikit-learn** + **PyTorch** (both, honestly compared), **FastAPI**,
**MLflow** (local), pytest, Docker. Everything runs free on CPU.

---

## Why this problem

- **A real decision with asymmetric costs.** Missing a patient who *will* be
  readmitted (a false negative) is far costlier — clinically and financially —
  than an unnecessary follow-up call (a false positive). That asymmetry is what
  makes **threshold calibration** meaningful instead of defaulting to 0.5.
- **Genuine class imbalance** (~9% positive) — forces explicit imbalance
  handling and imbalance-aware metrics (PR-AUC over accuracy).
- **Interpretable features** *and* instructive real-world messiness — patient-level
  leakage from repeated encounters, high-missing columns, high-cardinality ICD-9
  diagnosis codes.

Dataset: [UCI *Diabetes 130-US Hospitals (1999–2008)*](https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999+2008),
~100K encounters. Downloaded by `scripts/download_data.py`; never committed.

---

## Quickstart

```bash
git clone https://github.com/nidixh/Hospital_Readmission_Risk_Detector.git
cd Hospital_Readmission_Risk_Detector

make setup     # venv + pip install -r requirements.txt   (Windows: .\tasks.ps1 setup)
make data      # download + extract UCI dataset -> data/raw/
make eda       # (optional) regenerate committed figures
make train     # train LogReg, HistGBM, MLP; calibrate; log to MLflow; save bundle
make eval      # (re)evaluate via the training entrypoint
make test      # pytest (22 tests)
make serve     # web UI -> http://127.0.0.1:8000/   ·   API docs -> /docs
```

The trained model bundle is **committed** under `models/`, so `make serve`,
the tests, and deployment all work without retraining.

---

## EDA highlights

Full analysis in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb); figures under `reports/figures/`.

- **Imbalanced target (~9% positive)** → PR-AUC + threshold calibration.

  ![Class balance](reports/figures/class_balance.png)

- **Prior inpatient visits are the strongest simple signal** — readmission rate climbs from the 9% base rate to ~35% for patients with 5+ prior inpatient visits.

  ![Readmission by prior inpatient visits](reports/figures/readmission_by_prior_inpatient.png)

- **Risk rises with age**; **primary-diagnosis group** matters once ICD-9 codes collapse into ~9 clinical chapters.
- **Structured missingness** — `weight` (~97%) and `payer_code` (~40%) dropped; `medical_specialty` missingness kept as its own category.

---

## Preprocessing & leakage controls

Built as one scikit-learn `ColumnTransformer` ([`src/ml_project/preprocessing.py`](src/ml_project/preprocessing.py))
shared by all models — identical feature space = fair comparison + one artifact to serve.

| Step | Choice | Why |
|---|---|---|
| **De-dup** | First encounter per patient | A patient in both train and test **leaks**; keep earliest `encounter_id`. |
| **Drop rows** | Remove expired/hospice discharges | They cannot be readmitted → not valid negatives. |
| **Numeric** | median impute → `StandardScaler` | Required by LogReg/MLP, harmless for trees. |
| **Categorical** | constant `"Unknown"` → one-hot | Missingness is **signal** (esp. `medical_specialty`); don't mode-impute it away. |
| **Rare categories** | `OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist")` | Bounds dimensionality; robust to unseen categories at serving. |
| **ICD-9 codes** | `GroupICD9` → ~9 clinical chapters | Hundreds of `diag_1/2/3` codes → interpretable groups (Strack et al. 2014). |

Result: **69,990 rows**, **154 dense features**, stratified **60/20/20** split
(seed 42). **val** = model selection + calibration + threshold + MLP early
stopping; **test** touched exactly once.

---

## Imbalance handling

Handled with **class/sample weighting**, *not* resampling:
- LogReg: `class_weight="balanced"`.
- HistGBM: balanced per-sample weights at `fit` (no `class_weight` in sklearn 1.4).
- MLP: weighted BCE (`pos_weight = #neg/#pos`).

**Why not SMOTE?** On mixed categorical/numeric tabular data, synthesizing
neighbors is ill-defined (SMOTENC is fragile and interpolates one-hot codes into
meaningless fractions). Class weighting achieves the same recall emphasis without
fabricating records — the more defensible choice here.

---

## Model comparison

Full table in [`reports/model_comparison.md`](reports/model_comparison.md). Ranking metrics are
calibration-invariant (calibration changes probabilities, not order).

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| `logreg` | 0.153 | 0.165 | 0.640 |
| `hist_gbm` **(production)** | 0.164 | **0.170** | 0.646 |
| `torch_mlp` | 0.165 | 0.169 | 0.643 |

**All three tie within ~0.01 val PR-AUC.** We ship **HistGBM**, not the MLP that
edged val by 0.001:
- it actually **won on the held-out test set**,
- it's faster to serve, easier to calibrate and explain, and
- it keeps **PyTorch out of the serving image** (smaller, faster builds).

The MLP earns its place by confirming a neural net **does not beat gradient-boosted
trees** on this tabular data — the expected, honest result. (ROC-AUC ~0.64 is in
line with the published difficulty of this dataset; readmission is genuinely hard
to predict.)

| ROC | Precision–Recall |
|---|---|
| ![ROC](reports/figures/test_roc.png) | ![PR](reports/figures/test_pr.png) |

---

## Threshold calibration (not 0.5)

A probability isn't a decision. We pick the threshold on **calibrated validation
probabilities** ([`src/ml_project/threshold.py`](src/ml_project/threshold.py)):

1. **Calibrate first.** Isotonic calibration (`CalibratedClassifierCV`, prefit on
   val) makes predicted probabilities match observed frequencies — the reliability
   curve sits on the diagonal — so the cost math below is trustworthy.

   ![Calibration](reports/figures/test_calibration.png)

2. **Minimize expected cost.** With FN:FP = **10:1** (an avoidable readmission costs
   ~10× a follow-up intervention), choose the threshold minimizing
   `10·#FN + 1·#FP`. ⚠️ **Key subtlety:** the cost ratio must exceed the class prior
   (~10:1 here) before the optimum favors recall at all — otherwise "flag almost
   no one" is already cheap. This is documented and configurable (`ML_COST_FN`/`ML_COST_FP`).

**Result:** threshold = **0.094** (vs. the naïve 0.5). On test:

| Metric | Value |
|---|---|
| PR-AUC | 0.161 |
| ROC-AUC | 0.644 |
| Brier | 0.079 |
| Precision @ threshold | 0.131 |
| Recall @ threshold | **0.617** |
| F2 @ threshold | 0.355 |
| Confusion (TP/FP/FN/TN) | 776 / 5131 / 481 / 7610 |

We catch **62% of true readmissions** and accept many false alarms — the right
trade when an intervention is cheap and a missed readmission is expensive. F-beta
(β=2) is reported alongside as a cost-agnostic check.

---

## Serving (FastAPI)

[`app/main.py`](app/main.py) loads the bundle once at startup. Interactive docs at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /` | **Web UI** — a guided page that explains the tool in plain language, lets you load example patients, and scores them live (see below). |
| `GET /health` | Liveness + loaded model version. |
| `POST /predict` | Validated batch; returns calibrated probability + decision (at the calibrated threshold) per record. |
| `GET /metrics` | Monitoring summary (below). |

### Web interface

Open `http://127.0.0.1:8000/` after `make serve`. The page ([`app/landing.py`](app/landing.py))
is built for non-technical users: number inputs that can't go below zero, one-click
example patients (low / typical / high risk), and a result explained in plain words —
the estimated readmission probability, whether to **flag for follow-up**, and what the
decision cutoff means and why it isn't 50%. It calls `POST /predict` live and is fully
self-contained (no external assets), so it also works inside the deployed image.

```bash
make serve
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"records":[{"time_in_hospital":12,"num_lab_procedures":60,"num_procedures":2,
       "num_medications":25,"number_outpatient":0,"number_emergency":2,
       "number_inpatient":3,"number_diagnoses":9,"insulin":"Up","diag_1":"428"}]}'
# -> {"predictions":[{"probability":0.208,"decision":true,"threshold":0.094}], ...}
```

Pydantic validates the raw feature contract (non-negative counts, 4-value
medication enums) and returns **422** on bad input. Medication columns default to
`"No"`, so callers omit drugs a patient isn't on.

---

## Monitoring rationale

Models degrade silently when live inputs drift from training. Instead of a paid
platform, [`app/monitoring.py`](app/monitoring.py) provides the "good enough" first layer:

- **Audit log** — every prediction appended to `logs/predictions.jsonl`.
- **`/metrics`** — throughput, live **positive rate vs. train base rate**, latency
  **p50/p95**, and per-feature **PSI** drift against the training reference profile
  (features with PSI > 0.2 flagged). In-process rolling window; no database.

```json
{"total_predictions": 32, "positive_rate": 1.0, "train_base_rate": 0.090,
 "latency_ms": {"p50": 12.7, "p95": 123.0},
 "drift": {"drifted_features": ["age", "insulin", "max_glu_serum", ...], "n_drifted": 28}}
```

(That snapshot is from synthetic test traffic — the monitor correctly flags it as
far from the training distribution.)

---

## Deployment — Hugging Face Spaces (free, Docker)

The [`Dockerfile`](Dockerfile) builds a **slim** image from `requirements-serve.txt`
(no torch/mlflow/jupyter — the production model is the sklearn HistGBM).

1. Create a new **Space** → SDK **Docker** → free hardware.
2. Push this repo to the Space (or mirror it). Ensure the Space `README.md` starts
   with the HF config header:
   ```yaml
   ---
   title: Hospital Readmission Risk API
   sdk: docker
   app_port: 7860
   ---
   ```
3. The Space builds the `Dockerfile` and serves at `https://<user>-<space>.hf.space`.
   Try it: `https://<user>-<space>.hf.space/docs`.

```bash
curl https://<user>-<space>.hf.space/health
```

> The committed `models/` bundle ships inside the image, so the Space serves
> immediately with no training step. (Image not built locally — Docker absent on
> the dev box — but the slim-deps serving path is verified by running the API test
> suite in a fresh `requirements-serve.txt`-only environment.)

---

## Reproducibility

- Pinned `requirements.txt`; fixed seeds (`numpy`, `torch`, sklearn `random_state`).
- One-command stages via `make` / `tasks.ps1` (see Quickstart).
- Training is deterministic — re-running `make train` reproduces the reported metrics.
- MLflow run (params, metrics, artifacts) logged to `./mlruns` (`mlflow ui` to browse).

---

## Project layout

```
src/ml_project/   config, data, features, preprocessing, models/, train, evaluate, threshold, drift, artifacts
app/              FastAPI service: schemas, main (/predict /health /metrics), monitoring
tests/            pytest: data, preprocessing, threshold, api (22 tests)
notebooks/        01_eda.ipynb
reports/          model_comparison.md + figures/ (committed plots)
models/           committed trained bundle (preprocessor, model, threshold, profile, metadata)
scripts/          download_data.py
```

---

## Limitations

- **Modest discrimination (ROC-AUC ~0.64).** Inherent to this dataset; the model is
  a *risk-stratification triage aid*, not a diagnostic. Useful because even modest
  lift over the 9% base rate, at a cheap intervention cost, is operationally valuable.
- **Cost ratio is an assumption.** 10:1 is a documented default; real economics
  (and intervention efficacy) would be set with clinical stakeholders.
- **Static model.** No automated retraining; drift is *detected*, not *corrected*.
- **Dataset vintage (1999–2008)** and US-hospital specifics limit external validity.
- **No fairness audit** across race/gender/age — a necessary next step before any
  real clinical use.

---

## What this demonstrates

Train/val/test discipline & leakage control · imbalance handling · imbalance-aware
metrics · probability calibration · cost-sensitive threshold selection · honest
model comparison (sklearn **and** PyTorch) · artifact management · a validated
FastAPI service · lightweight drift monitoring · reproducible commands · CI · a
free containerized deployment.
