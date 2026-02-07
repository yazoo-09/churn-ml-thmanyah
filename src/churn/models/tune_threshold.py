import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = "data/processed/dataset_full_v2.parquet"


def eval_thresholds(y_true, y_score, thresholds):
    rows = []
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "positive_rate": float(y_pred.mean()),
            }
        )
    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(DATA)
    y = df["label_churn_14d"].astype(int).values
    X = df.drop(columns=["userId", "label_churn_14d"])

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # نجمع احتمالات out-of-fold لكل نقطة عشان نختار threshold بشكل عادل
    oof = np.zeros(len(y), dtype=float)

    for tr, te in cv.split(X, y):
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]

    pr_auc = average_precision_score(y, oof)
    ra_auc = roc_auc_score(y, oof)
    print(f"OOF PR-AUC : {pr_auc:.4f}")
    print(f"OOF ROC-AUC: {ra_auc:.4f}")

    thresholds = np.linspace(0.05, 0.95, 19)
    table = eval_thresholds(y, oof, thresholds)

    # أفضل threshold حسب F1
    best = table.sort_values("f1", ascending=False).head(1)
    print("\nBest threshold by F1:")
    print(best.to_string(index=False))

    # أعرض أفضل 5 thresholds للفهم
    print("\nTop 5 thresholds by F1:")
    print(table.sort_values("f1", ascending=False).head(5).to_string(index=False))

    # احفظ جدول للتقرير
    out_path = "reports/threshold_sweep_full.csv"
    table.to_csv(out_path, index=False)
    print(f"\n✅ Saved: {out_path}")


if __name__ == "__main__":
    main()
