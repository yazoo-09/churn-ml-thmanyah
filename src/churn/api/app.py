import os
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Default: load from local file for Docker-friendly setup
MODEL_PATH = os.getenv("MODEL_PATH", "models/baseline_logreg.joblib")
THRESHOLD = float(os.getenv("CHURN_THRESHOLD", "0.50"))

app = FastAPI(
    title="Churn Prediction API",
    version="0.1.0",
    description="Predict churn probability based on precomputed user-level features.",
)


class PredictRequest(BaseModel):
    n_events_30d: float
    n_sessions_30d: float
    n_active_days_30d: float

    n_nextsong_30d: float
    n_thumbsup_30d: float
    n_thumbsdown_30d: float
    n_ads_30d: float
    n_addfriend_30d: float
    n_addplaylist_30d: float

    n_unique_artists_30d: float
    n_unique_songs_30d: float

    total_listen_secs_30d: float
    avg_song_len_30d: Optional[float] = Field(default=None)

    was_paid_in_window: float

    n_downgrade_intent_7d: float
    n_cancel_7d: float

    thumbs_up_rate: float
    thumbs_down_rate: float
    ads_rate: float


@app.on_event("startup")
def load_model() -> None:
    global model
    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_path": MODEL_PATH, "threshold": THRESHOLD}


@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame([req.model_dump()])
    proba = float(model.predict_proba(df)[:, 1][0])
    decision = int(proba >= THRESHOLD)
    return {
        "p_churn": proba,
        "decision": decision,
        "threshold": THRESHOLD,
        "model_path": MODEL_PATH,
    }
