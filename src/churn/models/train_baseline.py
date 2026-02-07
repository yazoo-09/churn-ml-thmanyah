import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/dataset_full_v2.parquet")
EXPERIMENT_NAME = "churn_baselines"
MLRUNS_DIR = Path("mlruns")  # نخزن محليًا داخل المشروع


def recall_at_k(y_true, y_score, k=0.2):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    top_n = max(1, int(round(k * n)))
    idx = np.argsort(-y_score)[:top_n]
    return float(y_true[idx].sum() / max(1, y_true.sum()))


def main():
    if not DATA.exists():
        raise SystemExit(f"❌ Dataset not found: {DATA}")

    # إعداد MLflow محليًا
    mlflow.set_tracking_uri(f"file:{MLRUNS_DIR.resolve()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_parquet(DATA)
    y = df["label_churn_14d"].astype(int)
    X = df.drop(columns=["userId", "label_churn_14d"])

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
    }

    with mlflow.start_run(run_name=f"logreg__{DATA.stem}") as run:
        # log params
        mlflow.log_param("model", "logistic_regression")
        mlflow.log_param("dataset", str(DATA))
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("imputer", "median")
        mlflow.log_param("scaler", "standard")
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("solver", "liblinear")
        mlflow.log_param("max_iter", 2000)

        res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, return_estimator=True)

        # log metrics (means)
        metrics = {}
        for k, v in res.items():
            if k.startswith("test_"):
                metrics[k[5:]] = float(np.mean(v))
                metrics[f"{k[5:]}_std"] = float(np.std(v))

        # Recall@K على كل fold باستخدام احتمالات
        r20, r10 = [], []
        for est, (_, test_idx) in zip(res["estimator"], cv.split(X, y)):
            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]
            proba = est.predict_proba(X_test)[:, 1]
            r20.append(recall_at_k(y_test, proba, k=0.2))
            r10.append(recall_at_k(y_test, proba, k=0.1))

        metrics["recall_at_20pct"] = float(np.mean(r20))
        metrics["recall_at_20pct_std"] = float(np.std(r20))
        metrics["recall_at_10pct"] = float(np.mean(r10))
        metrics["recall_at_10pct_std"] = float(np.std(r10))

        for mk, mv in metrics.items():
            mlflow.log_metric(mk, mv)

        # اطبع النتائج
        print(f"Dataset: {DATA}")
        print("CV mean scores:")
        for name in ["roc_auc", "pr_auc", "f1", "recall", "precision"]:
            print(f"- {name}: {metrics[name]:.4f} ± {metrics[name + '_std']:.4f}")
        print(
            f"\nRecall@20% (mean): {metrics['recall_at_20pct']:.4f} ± {metrics['recall_at_20pct_std']:.4f}"
        )
        print(
            f"Recall@10% (mean): {metrics['recall_at_10pct']:.4f} ± {metrics['recall_at_10pct_std']:.4f}"
        )

        # log artifact لو موجود (threshold sweep)
        sweep = Path("reports/threshold_sweep_full.csv")
        if sweep.exists():
            mlflow.log_artifact(str(sweep))

        # حفظ نموذج نهائي مدرب على كامل البيانات (للاستخدام في API لاحقًا)
        pipe.fit(X, y)
        mlflow.sklearn.log_model(pipe, artifact_path="model")

        print(f"\n✅ MLflow run id: {run.info.run_id}")
        print(f"✅ Tracking dir: {MLRUNS_DIR.resolve()}")


if __name__ == "__main__":
    main()
