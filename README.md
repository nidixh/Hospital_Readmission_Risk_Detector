# Hospital Readmission Risk — End-to-End ML

Predicting **30-day hospital readmission** for diabetic patients, framed as a real
operational decision: *which discharged patients should be flagged for a
post-discharge intervention (follow-up call, medication review, scheduled visit)?*

This repository is a full ML **lifecycle**, not a notebook:

> **data → preprocessing → training → evaluation → threshold calibration →
> serving (FastAPI) → monitoring (drift) → deployment (Hugging Face Spaces)**

> **Status:** under active construction — see commit history for the incremental build.

---

## Why this problem

- **A real decision with asymmetric costs.** Missing a patient who *will* be
  readmitted (a false negative) is far costlier — clinically and financially —
  than an unnecessary follow-up call (a false positive). That asymmetry is what
  makes **threshold calibration** meaningful instead of defaulting to 0.5.
- **Genuine class imbalance** (~11% positive) — forces explicit imbalance
  handling and metric choices appropriate to skewed data (PR-AUC over raw
  accuracy).
- **Interpretable, defensible features** — and instructive real-world messiness:
  patient-level leakage from repeated encounters, high-missing columns, and
  high-cardinality ICD-9 diagnosis codes.

Dataset: [UCI *Diabetes 130-US Hospitals (1999–2008)*](https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999+2008)
(~100K encounters). Downloaded by `scripts/download_data.py`; never committed.

---

## Quickstart

```bash
# 1. Environment (Windows: use .\tasks.ps1 <task> instead of make)
make setup          # venv + pip install -r requirements.txt

# 2. Data
make data           # download + extract UCI dataset -> data/raw/

# 3. Explore (optional; regenerates committed figures)
make eda

# 4. Train + evaluate
make train          # trains LogReg, HistGBM, PyTorch MLP; logs to MLflow; saves artifacts
make eval           # final test-set metrics + plots

# 5. Test + serve
make test
make serve          # http://127.0.0.1:8000/docs
```

Windows PowerShell users: `.\tasks.ps1 setup`, `.\tasks.ps1 data`, etc.

---

## EDA highlights

Full analysis in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb); figures are committed under `reports/figures/`.

- **Imbalanced target (~9% positive)** — drives the choice of PR-AUC and threshold calibration.

  ![Class balance](reports/figures/class_balance.png)

- **Prior inpatient visits are the strongest simple signal** — readmission rate climbs from the 9% base rate to ~35% for patients with 5+ prior inpatient visits.

  ![Readmission by prior inpatient visits](reports/figures/readmission_by_prior_inpatient.png)

- **Risk rises with age**, and **primary-diagnosis group** matters once ICD-9 codes are collapsed into ~9 clinical chapters (`reports/figures/readmission_by_age.png`, `readmission_by_diag_group.png`).
- **Structured missingness** — `weight` (~97%) and `payer_code` (~40%) are dropped; `medical_specialty` missingness is kept as its own category rather than mode-imputed.

## Sections (filled in as the build progresses)

- [ ] Preprocessing & leakage controls
- [ ] Imbalance handling
- [ ] Model comparison table
- [ ] Threshold calibration explanation
- [ ] Serving (API contract)
- [ ] Monitoring rationale
- [ ] Deployment steps (Hugging Face Spaces)
- [ ] Limitations

---

## Project layout

```
src/ml_project/   # data, preprocessing, models, training, evaluation, threshold, artifacts
app/              # FastAPI service: /predict, /health, /metrics + monitoring
tests/            # pytest: preprocessing, threshold, API
notebooks/        # EDA
reports/figures/  # committed plots
models/           # saved artifacts (preprocessor, model, threshold, reference profile)
scripts/          # data download
```
