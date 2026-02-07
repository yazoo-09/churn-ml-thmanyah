import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/dataset_full_v2.parquet")


def recall_at_k(y_true, y_score, k=0.2) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    top_n = max(1, int(round(k * n)))
    idx = np.argsort(-y_score)[:top_n]
    return float(y_true[idx].sum() / max(1, y_true.sum()))


def mean_std(a) -> tuple[float, float]:
    return float(np.mean(a)), float(np.std(a))


def main() -> None:
    df = pd.read_parquet(DATA)
    y = df["label_churn_14d"].astype(int).values
    X = df.drop(columns=["userId", "label_churn_14d"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pr_list: list[float] = []
    roc_list: list[float] = []
    f1_list: list[float] = []
    prec_list: list[float] = []
    rec_list: list[float] = []
    r20_list: list[float] = []
    r10_list: list[float] = []

    for fold, (tr, te) in enumerate(cv.split(X, y), start=1):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y[tr], y[te]

        model = CatBoostClassifier(
            iterations=800,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=False,
        )

        model.fit(X_tr, y_tr)

        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)

        pr = average_precision_score(y_te, proba)
        roc = roc_auc_score(y_te, proba)
        f1 = f1_score(y_te, pred, zero_division=0)
        prec = precision_score(y_te, pred, zero_division=0)
        rec = recall_score(y_te, pred, zero_division=0)

        pr_list.append(float(pr))
        roc_list.append(float(roc))
        f1_list.append(float(f1))
        prec_list.append(float(prec))
        rec_list.append(float(rec))

        r20_list.append(recall_at_k(y_te, proba, k=0.2))
        r10_list.append(recall_at_k(y_te, proba, k=0.1))

        print(f"Fold {fold}: PR-AUC={pr:.4f}, ROC-AUC={roc:.4f}, F1={f1:.4f}")

    print(f"\nDataset: {DATA}")

    m, s = mean_std(roc_list)
    print(f"ROC-AUC: {m:.4f} ± {s:.4f}")

    m, s = mean_std(pr_list)
    print(f"PR-AUC : {m:.4f} ± {s:.4f}")

    m, s = mean_std(f1_list)
    print(f"F1     : {m:.4f} ± {s:.4f}")

    m, s = mean_std(rec_list)
    print(f"Recall : {m:.4f} ± {s:.4f}")

    m, s = mean_std(prec_list)
    print(f"Prec.  : {m:.4f} ± {s:.4f}")

    m, s = mean_std(r20_list)
    print(f"Recall@20%: {m:.4f} ± {s:.4f}")

    m, s = mean_std(r10_list)
    print(f"Recall@10%: {m:.4f} ± {s:.4f}")


if __name__ == "__main__":
    main()
