from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed/dataset_full_v2.parquet")
OUT = Path("models/baseline_logreg.joblib")


def main() -> None:
    df = pd.read_parquet(DATA)
    y = df["label_churn_14d"].astype(int)
    X = df.drop(columns=["userId", "label_churn_14d"])

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")),
        ]
    )

    model.fit(X, y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT)

    print(f"✅ Saved model: {OUT}")


if __name__ == "__main__":
    main()
