# Serving image for Hugging Face Spaces (Docker SDK).
# Uses the SLIM deps (requirements-serve.txt) -- no torch/mlflow/jupyter --
# because the production model is the calibrated scikit-learn HistGBM.
FROM python:3.11-slim

# HF Spaces serves on port 7860.
ENV PORT=7860 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install slim serving deps first (better layer caching).
COPY requirements-serve.txt ./
RUN pip install --upgrade pip && pip install -r requirements-serve.txt

# Register the ml_project package without pulling extra deps.
COPY pyproject.toml ./
COPY src ./src
RUN pip install -e . --no-deps

# Application code + the committed trained bundle.
COPY app ./app
COPY models ./models

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
