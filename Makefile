# Documented commands for the full lifecycle. See tasks.ps1 for PowerShell.
# Usage: make <target>
.DEFAULT_GOAL := help
PY := python

.PHONY: help setup data eda train eval test serve clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## Create venv and install full (training) dependencies
	$(PY) -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

data:  ## Download + extract the UCI dataset into data/raw/
	$(PY) scripts/download_data.py

eda:  ## Execute the EDA notebook (writes PNGs to reports/figures/)
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

train:  ## Train all 3 models, log to MLflow, save artifacts
	$(PY) -m ml_project.train

eval:  ## Re-evaluate saved artifacts on the test set (metrics + plots)
	$(PY) -m ml_project.evaluate

test:  ## Run the test suite
	pytest

serve:  ## Run the FastAPI app locally (http://127.0.0.1:8000/docs)
	uvicorn app.main:app --reload

clean:  ## Remove processed data, models, and caches (keeps raw download)
	rm -rf data/processed/* models/* .pytest_cache .ruff_cache
