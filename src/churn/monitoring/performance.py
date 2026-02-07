from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DATA_DEFAULT = Path("data/processed/dataset_full_v2.parquet")
MODEL_PATH = Path("models/baseline_logreg.joblib")
REPORT_DIR = Path("reports/monitoring")
OUT_FILE = REPORT_DIR / "perf_report.json"

LABEL_COL = "label_churn_14d"
DROP_COLS = {"userId", LABEL_COL}


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: float) -> float:
    n = len(y_true)
    top_n = max(1, int(round(k * n)))
    idx = np.argsort(-y_score)[:top_n]
    denom = max(1, int(y_true.sum()))
    return float(y_true[idx].sum() / denom)


def main() -> None:
    import sys

    dataset_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DEFAULT

    df = pd.read_parquet(dataset_path)
    y = df[LABEL_COL].astype(int).to_numpy()
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba(X)[:, 1]

    pr_auc = float(average_precision_score(y, proba))
    roc_auc = float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else float("nan")

    r10 = recall_at_k(y, proba, 0.10)
    r20 = recall_at_k(y, proba, 0.20)

    report = {
        "dataset": str(dataset_path),
        "n_rows": int(df.shape[0]),
        "label_rate": float(y.mean()),
        "model_path": str(MODEL_PATH),
        "metrics": {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "recall_at_10pct": r10,
            "recall_at_20pct": r20,
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ Saved performance report: {OUT_FILE}")
    print("Metrics:")
    print(f"- PR-AUC : {pr_auc:.4f}")
    print(f"- ROC-AUC: {roc_auc:.4f}")
    print(f"- Recall@10%: {r10:.4f}")
    print(f"- Recall@20%: {r20:.4f}")


if __name__ == "__main__":
    main()
