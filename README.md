# Customer Churn Prediction — Thmanyah Take-Home

This repository builds a churn prediction pipeline for a subscription-based music streaming product using event logs.

## Project Structure

- `src/churn/data/` — dataset builders (time-based cutoff, leakage-safe)
- `src/churn/models/` — training, threshold tuning, model export
- `src/churn/api/` — FastAPI app
- `src/churn/pipelines/` — periodic retraining pipeline
- `src/churn/monitoring/` — data drift + performance monitoring
- `reports/` — technical reports + monitoring outputs
- `models/` — exported model artifact used by the API/Docker (`baseline_logreg.joblib`)
- `assets/fonts/` — IBM Plex Sans Arabic (used for PDF)

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

