# Customer Churn Prediction (Subscription Music Platform) — Thmanyah

> **Arabic report font:** IBM Plex Sans Arabic (OTF)  
> **Font path:** `assets/fonts/IBM-Plex-Sans-Arabic/`  
> *(The font is included in the repository to ensure consistent PDF rendering locally and in Docker.)*

---

## 1) Overview

### Objective
Build a machine learning model that predicts which users are most likely to cancel their subscription in a subscription-based music streaming product, using event logs. The practical goal is to help Retention teams focus on a small “highest-risk” segment and take proactive actions.

### Executive Summary
- The dataset consists of **event logs** (events per user) with a timestamp column `ts` and an event type column `page`.
- Churn is defined using an explicit final event: **`Cancellation Confirmation`**.
- To prevent leakage, the dataset is built with a **time-based design**: per-user cutoff + features from the **30 days** before the cutoff + label from the **14 days** after the cutoff.
- As a baseline, **Logistic Regression** is trained with class balancing and evaluated using metrics suitable for class imbalance (PR-AUC and Recall@K).
- **MLflow** is integrated for experiment tracking.
- The model is exposed via **FastAPI** and packaged with **Docker** for a consistent runtime environment.

---

## 2) Data Understanding & Churn Definition

### 2.1 Data Schema
The data is JSON event logs. Key columns:
- `userId`: user identifier
- `ts`: event time (BIGINT) — treated as milliseconds and converted to timestamp
- `page`: event/page type (e.g., `NextSong`, `Login`, `Logout`, ...)

The mini dataset contains:
- **286,500** events
- **18** columns  
Schema and a sample are saved in: `reports/schema_mini.json`.

### 2.2 Churn Definition
Churn is defined using an explicit, final event in the logs:
- **A user is considered churned if `Cancellation Confirmation` appears.**

There are also “intent/signal” events that may precede churn:
- `Cancel`, `Downgrade`, `Submit Downgrade`  
These are not used as labels, but can be strong features **as long as they occur before the prediction cutoff**, to avoid leakage.

---

## 3) Dataset Construction & Leakage Prevention

### 3.1 Why Leakage Is Risky Here
This is a timeline dataset; any features computed from events after the prediction moment would leak future information and inflate performance. Therefore, time-based dataset construction is a core part of the solution.

### 3.2 Cutoff Strategy and Time Windows
The design is:
- **Lookback Window = 30 days**: build features from the 30 days before the cutoff.
- **Prediction Horizon = 14 days**: label whether churn happens within 14 days after the cutoff.

**Per-user cutoff_time:**
- If the user has `Cancellation Confirmation`:
  - `cutoff_time = churn_confirm_time - 14 days`
- If the user does not churn:
  - `cutoff_time = last_event_time - 14 days`

**Label:**
- `label_churn_14d = 1` if `Cancellation Confirmation` happens within `(cutoff_time, cutoff_time + 14 days]`
- Otherwise `0`

With this setup, features are strictly computed from the past, and the label is derived from the future inside the chosen horizon.

### 3.3 Generated Datasets (Artifacts)
User-level datasets are produced and saved as parquet:

- **mini v1** (counts-only — to validate the pipeline):
  - `data/processed/dataset_mini_v1.parquet`
  - users = **196**
  - churn positives = **37** (~18.9%)

- **mini v2** (stronger behavioral features):
  - `data/processed/dataset_mini_v2.parquet`

- **full v2** (closest to the target training scenario):
  - `data/processed/dataset_full_v2.parquet`
  - users = **383**
  - churn positives = **67** (~17.5%)

### 3.4 Decision Log
- **Churn definition:** `Cancellation Confirmation` was chosen because it is explicit and final, avoiding ambiguity common in inactivity-based definitions.
- **Leakage prevention:** features come only from events before `cutoff_time`; the label comes from events after it (within the horizon).
- **Lookback = 30 days:** captures recent behavior (more representative of current risk).
- **Horizon = 14 days:** actionable for retention interventions.
- **Evaluation metrics:** PR-AUC and Recall@K match the imbalanced setting and a top-K targeting use case.
- **Baseline model:** Logistic Regression provides a clear and interpretable baseline.

---

## 4) Modeling & Evaluation

### 4.1 Baseline Model
The baseline is **Logistic Regression** because:
- it is fast and interpretable,
- it helps validate the end-to-end pipeline before trying more complex models,
- it works well as a starting point for tabular features.

Configuration:
- Median imputation for missing values (observed in `avg_song_len_30d` for users with no `NextSong` events inside the lookback window)
- StandardScaler
- `class_weight="balanced"`
- 5-fold Stratified Cross-Validation

### 4.2 Metrics Used (and Why)
With class imbalance, accuracy is not meaningful. The focus is on:
- **PR-AUC (Average Precision)** as the primary metric
- ROC-AUC as a secondary indicator
- Precision / Recall / F1
- **Recall@K** because operationally we often intervene on a top-risk segment (e.g., top 10% or 20%).

### 4.3 Feature Improvement Results (mini)
Two feature versions were compared:

- **v1 (counts only) on mini:**
  - ROC-AUC ≈ 0.584
  - PR-AUC ≈ 0.322
  - F1 ≈ 0.274
  - Recall@20% ≈ 0.243

- **v2 (diversity + rates + “recent intent” + imputation) on mini:**
  - ROC-AUC ≈ 0.665
  - PR-AUC ≈ 0.342
  - F1 ≈ 0.389
  - Recall@20% ≈ 0.379

This improvement suggests that behavioral features (rates/diversity/recent intent signals) are more informative than raw counts.

### 4.4 Baseline Results on full (closest to reality)
On `dataset_full_v2.parquet`:
- ROC-AUC ≈ **0.598**
- PR-AUC ≈ **0.277**
- F1 ≈ **0.329**
- Recall@20% ≈ **0.301**
- Recall@10% ≈ **0.135**

> Note: metrics may vary slightly across reruns due to CV splits and/or data updates; the primary focus is on a correct time-based methodology and consistent evaluation.

### 4.5 Lightweight Error Analysis
A lightweight error analysis was performed on mini to inspect false positives/negatives. The relatively high FP rate is expected because:
- predicting within a 14-day horizon can flag users who are “at risk” but do not churn within that exact window,
- some signals (ads/friction/behavior changes) correlate with risk but do not guarantee churn.

### 4.6 Non-linear Model Trial
A **CatBoostClassifier** (non-linear) was tested on full v2 but did not outperform the baseline in this iteration (lower PR-AUC and F1). The Logistic Regression baseline was kept as the stable starting point, with room to revisit non-linear models after further feature work and systematic tuning.

### 4.7 Threshold Tuning
Multiple decision thresholds were evaluated using Out-of-Fold probabilities to reduce bias.

- Best threshold by **F1**: **0.50**
  - Precision ≈ 0.246
  - Recall ≈ 0.493
  - F1 ≈ 0.328

Lower thresholds substantially increase recall:
- threshold 0.40 yields Recall ≈ 0.746, but flags a larger portion of users as high-risk.

Full sweep results are saved in: `reports/threshold_sweep_full.csv`.

---

## 5) Periodic Retraining

### 5.1 Why Retraining Is Needed
Subscription products often experience behavior changes over time (seasonality, marketing campaigns, content shifts, product changes). A periodic retraining mechanism helps keep the model aligned with current behavior.

### 5.2 What Was Implemented
A simple retraining pipeline was implemented:
1) Rebuild the dataset (full v2)
2) Train the baseline and log results to MLflow
3) Export a Docker-friendly local model artifact

Script:
- `src/churn/pipelines/retrain.py`

Run it via:
- `python -m src.churn.pipelines.retrain`
- or `make retrain`

Outputs:
- Dataset: `data/processed/dataset_full_v2.parquet`
- Docker/API model: `models/baseline_logreg.joblib`
- A new MLflow run (recent example): `cb17588b611745038036c4b7b34bbb69`

### 5.3 Scheduling (Practical Proposal)
- Weekly or bi-weekly runs depending on data volume and drift.
- Schedule via Cron in the runtime environment or via CI/CD when data access is available.

---

## 6) Serving & Packaging (FastAPI + Docker + Tooling)

### 6.1 API (FastAPI)
The model is served via FastAPI:
- `GET /health` — service readiness + `model_path` and `threshold`
- `POST /predict` — expects user-level features and returns:
  - `p_churn`
  - `decision` (based on threshold)
  - `model_path` (the loaded artifact)

API module:
- `src/churn/api/app.py`

> Design note: since the model operates on user-level features, this implementation expects precomputed features. Computing features on-demand from raw event logs would require an additional online aggregation layer, typically beyond the scope of this assignment.

### 6.2 Docker
Docker packaging is provided for a consistent runtime.  
The container loads a **local exported model artifact** (`models/baseline_logreg.joblib`) to avoid relying on `mlruns` inside the image.

- Dockerfile: `Dockerfile`
- dockerignore: `.dockerignore`

Commands:
- Build: `docker build -t churn-ml:latest .`
- Run : `docker run --rm -p 8000:8000 churn-ml:latest`

### 6.3 Code Quality & Makefile
Tooling:
- ruff + black + pre-commit

Makefile targets:
- `make lint`
- `make format`
- `make train`
- `make threshold`
- `make retrain`
- `make api`

---

## 7) Experiment Tracking (MLflow)

MLflow is integrated locally via `mlruns/` and logs:
- experiment parameters (dataset/model params)
- metrics (PR-AUC/ROC-AUC/F1/Recall@K)
- model artifacts

Example runs:
- earlier run: `fad3133aa1e34fbe83970dacf5d30a2e`
- retrain run (recent): `cb17588b611745038036c4b7b34bbb69`

> Note: running `make retrain` creates a new MLflow run automatically, and also refreshes the local Docker/API model artifact under `models/`.

Open the UI:
- `mlflow ui --backend-store-uri ./mlruns --port 5000`

---

## 8) Monitoring (Data Drift / Concept Drift)

### 8.1 Data Drift
A lightweight approach is proposed to monitor feature distribution drift over time:
- Track key numeric features (e.g., `n_nextsong_30d`, `ads_rate`, `thumbs_up_rate`, `n_active_days_30d`)
- Compare weekly/monthly distributions against a training baseline
- Use PSI or KS-test and alert on threshold breaches

### 8.2 Concept / Performance Drift
- Track PR-AUC and Recall@K on a recent time window
- If metrics degrade noticeably:
  - retrain,
  - or revisit churn definition / horizon / features.

---

## 9) Challenges & Future Improvements

### 9.1 Challenges
- Churn is often ambiguous in event logs, but an explicit event (`Cancellation Confirmation`) helped reduce ambiguity.
- Class imbalance required careful metric selection.
- Leakage risk is high in event logs; a strict time-based cutoff/lookback/horizon design was used.
- The full dataset has a limited user count (383), so a clear baseline was preferred before heavy tuning.

### 9.2 Future Improvements
- Additional time-based features:
  - session gap statistics
  - activity trend over the last 2 weeks
  - recency of last activity
- Systematic tuning for non-linear models (LightGBM/XGBoost/CatBoost)
- Operational targeting improvements:
  - top-K ranking as the primary product output (instead of a fixed threshold),
  - or threshold selection aligned with FP/FN costs.
- Expand monitoring into a lightweight dashboard.

---

## Trackable Artifacts
- Schema + sample: `reports/schema_mini.json`
- Dataset mini v1: `data/processed/dataset_mini_v1.parquet`
- Dataset mini v2: `data/processed/dataset_mini_v2.parquet`
- Dataset full v2: `data/processed/dataset_full_v2.parquet`
- Threshold sweep: `reports/threshold_sweep_full.csv`
- Docker/API model: `models/baseline_logreg.joblib`
- MLflow runs: `mlruns/`

---

## Reproducibility Checklist

1) Activate environment:
- `source .venv/bin/activate`

2) Build full dataset:
- `python -m src.churn.data.build_dataset_full_v2`

3) Train baseline (MLflow logging):
- `python -m src.churn.models.train_baseline data/processed/dataset_full_v2.parquet`

4) Threshold tuning:
- `python -m src.churn.models.tune_threshold`

5) Periodic retraining:
- `python -m src.churn.pipelines.retrain`
- or `make retrain`

6) Run API locally:
- `make api`
- or `uvicorn src.churn.api.app:app --host 0.0.0.0 --port 8000 --reload`

7) Run Docker:
- `docker build -t churn-ml:latest .`
- `docker run --rm -p 8000:8000 churn-ml:latest`
