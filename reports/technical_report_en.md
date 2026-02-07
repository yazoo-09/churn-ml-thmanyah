# Customer Churn Prediction — Technical Report (Thmanyah)

> **Arabic font used for the PDF (AR report):** IBM Plex Sans Arabic (OTF)  
> **Font path in repo:** `assets/fonts/IBM-Plex-Sans-Arabic/`  
> *(The font is vendored to ensure consistent PDF rendering locally and in Docker.)*

---

## 1) Overview

### Goal
Build a machine learning model to predict which users are likely to cancel their subscription for a music streaming service, based on event logs. The practical goal is to enable retention workflows by targeting the highest-risk segment (top-K users).

### Executive summary
- The data consists of **event logs** with key columns: `userId`, `ts` (timestamp), and `page` (event type).
- Churn is defined using an explicit and final event in the logs: **`Cancellation Confirmation`**.
- To prevent data leakage, we use a **time-aware** approach: per-user `cutoff_time`, features computed from the **30 days** before the cutoff, and labels defined over a **14-day** prediction horizon after the cutoff.
- A **Logistic Regression** baseline (balanced class weights) is used as an interpretable starting point and evaluated with metrics suitable for class imbalance (PR-AUC and Recall@K).
- Experiments and models are tracked with **MLflow**.

---

## 2) Data Understanding & Churn Definition

### 2.1 Data schema
The dataset is a JSON event log. Core columns:
- `userId`: user identifier
- `ts`: BIGINT timestamp (treated as milliseconds and converted to timestamp)
- `page`: event type (e.g., `NextSong`, `Login`, `Logout`, ...)

Mini dataset summary:
- **286,500** events
- **18** columns  
Schema artifact: `reports/schema_mini.json`.

### 2.2 Churn definition
Churn is defined using a clear terminal event:
- A user is considered churned if they have a `page == "Cancellation Confirmation"` event.

Other events such as `Cancel`, `Downgrade`, and `Submit Downgrade` may indicate churn intent. They are used only as features **before** the prediction point.

---

## 3) Dataset Construction & Leakage Prevention

### 3.1 Why leakage is critical here
Event logs are temporal. Any feature computed using events after the prediction point will artificially inflate performance. Therefore, the label and the features must be separated in time.

### 3.2 Cutoff strategy and windows
We use:
- **Lookback window:** 30 days before cutoff (feature window)
- **Prediction horizon:** 14 days after cutoff (label window)

Per-user cutoff:
- If the user has churn confirmation:
  - `cutoff_time = churn_confirm_time - 14 days`
- Otherwise:
  - `cutoff_time = last_event_time - 14 days`

Label definition:
- `label_churn_14d = 1` if `Cancellation Confirmation` occurs within `(cutoff_time, cutoff_time + 14 days]`, else `0`.

### 3.3 Built datasets (artifacts)
User-level datasets are stored as parquet:

- Mini v1 (sanity-check pipeline):
  - `data/processed/dataset_mini_v1.parquet`
  - users: **196**
  - positives: **37** (~18.9%)

- Mini v2 (stronger features):
  - `data/processed/dataset_mini_v2.parquet`

- Full v2 (main training dataset):
  - `data/processed/dataset_full_v2.parquet`
  - users: **383**
  - positives: **67** (~17.5%)

### 3.4 Decision log
- **Churn definition:** `Cancellation Confirmation` is explicit and final, reducing ambiguity vs inactivity-based definitions.
- **Leakage prevention:** features strictly computed from events before `cutoff_time`.
- **Lookback = 30d:** captures recent behavior.
- **Horizon = 14d:** practical retention window.
- **Metrics:** PR-AUC and Recall@K are prioritized due to class imbalance and top-K targeting.
- **Baseline model:** Logistic Regression for interpretability and strong baseline behavior.

---

## 4) Modeling & Evaluation

### 4.1 Baseline model
We start with **Logistic Regression** using:
- Median imputation for rare missing values (e.g., `avg_song_len_30d` can be NaN when no `NextSong` exists in the window)
- StandardScaler
- `class_weight="balanced"`
- 5-fold Stratified CV

### 4.2 Metrics
- **PR-AUC (Average Precision):** primary metric for imbalance
- ROC-AUC: auxiliary metric
- Precision/Recall/F1
- **Recall@K:** measures how many churners are captured when targeting top-K% highest-risk users

### 4.3 Feature iterations (mini)
- v1 (counts-only) on mini:
  - ROC-AUC ≈ 0.584, PR-AUC ≈ 0.322, F1 ≈ 0.274
  - Recall@20% ≈ 0.243

- v2 (diversity + rates + recent intent + imputer) on mini:
  - ROC-AUC ≈ 0.665, PR-AUC ≈ 0.342, F1 ≈ 0.389
  - Recall@20% ≈ 0.379

### 4.4 Baseline performance (full v2)
On `dataset_full_v2.parquet`:
- ROC-AUC ≈ **0.598**
- PR-AUC ≈ **0.277**
- F1 ≈ **0.329**
- Recall@20% ≈ **0.301**
- Recall@10% ≈ **0.135**

### 4.5 Error analysis (quick pass)
A quick error analysis on the mini split shows many false positives, which is expected:
- Some users may be “at risk” but do not cancel within the fixed 14-day horizon.
- Behavioral intent signals can be strong yet not deterministically followed by churn confirmation.

### 4.6 Non-linear model attempt
CatBoost was tested on full v2 but did not outperform the Logistic Regression baseline (lower PR-AUC / F1). The baseline was kept as the stable starting point.

### 4.7 Threshold tuning
Thresholds were tested using out-of-fold probabilities:
- Best F1 threshold: **0.50**
  - Precision ≈ 0.246, Recall ≈ 0.493, F1 ≈ 0.328
- Lower thresholds can increase recall significantly (e.g., 0.40 yields Recall ≈ 0.746) at the cost of targeting a much larger segment.

Sweep saved at: `reports/threshold_sweep_full.csv`.

---

## 5) Periodic Retraining (Plan)

### Why retraining
User behavior shifts due to seasonality, product changes, campaigns, and content changes.

### Proposed strategy
- Retrain weekly or bi-weekly depending on drift and data volume
- Rebuild the dataset using the same windows/definition
- Evaluate on a recent time split before promotion
- Track all runs in MLflow and maintain a production alias/stage

---

## 6) Serving & Packaging (Plan)

### FastAPI
Expose a simple `POST /predict` endpoint:
- Input: feature vector (user-level features)
- Output: churn probability `p_churn`, decision based on chosen threshold, and model version

### Packaging
- `src/churn/data/`: dataset building
- `src/churn/models/`: training & evaluation
- `src/churn/api/`: serving
- `src/churn/monitoring/`: drift monitoring

### Docker & quality tools
- Dockerfile for reproducible runtime
- `ruff`, `black`, `pre-commit`, `Makefile`

---

## 7) Experiment Tracking (MLflow)

MLflow is used to log:
- parameters (dataset, model, preprocessing)
- metrics (PR-AUC / ROC-AUC / F1 / Recall@K)
- artifacts (e.g., threshold sweep CSV)
- trained model as an MLflow artifact

Example Run ID: `fad3133aa1e34fbe83970dacf5d30a2e`

---

## 8) Monitoring & Drift (Plan)

### Data drift
Track feature distribution changes (e.g., `ads_rate`, `thumbs_up_rate`, `n_active_days_30d`) using PSI or KS tests.

### Concept/performance drift
Track PR-AUC and Recall@K over recent slices. Trigger retraining if metrics degrade meaningfully.

---

## 9) Challenges & Improvements

### Challenges
- Leakage risk is high in temporal event logs.
- Class imbalance requires appropriate metrics.
- The full dataset is not extremely large (383 users), so a strong baseline is valuable before heavy tuning.

### Improvements
- Add richer temporal features (session gaps, trend features, recency)
- Tune non-linear models (LightGBM/XGBoost/CatBoost) once feature set is stronger
- Prefer top-K targeting in production rather than a fixed threshold when business constraints are defined
- Add dashboards for monitoring

---

## Artifacts
- Schema: `reports/schema_mini.json`
- Mini v1: `data/processed/dataset_mini_v1.parquet`
- Mini v2: `data/processed/dataset_mini_v2.parquet`
- Full v2: `data/processed/dataset_full_v2.parquet`
- Threshold sweep: `reports/threshold_sweep_full.csv`
- MLflow runs: `mlruns/`

---

## Reproducibility checklist
1) Activate env:
   - `source .venv/bin/activate`
2) Build full dataset:
   - `python -m src.churn.data.build_dataset_full_v2`
3) Train baseline (logs to MLflow):
   - `python -m src.churn.models.train_baseline data/processed/dataset_full_v2.parquet`
4) Threshold sweep:
   - `python -m src.churn.models.tune_threshold`
