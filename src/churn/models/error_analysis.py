import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_parquet("data/processed/dataset_mini_v1.parquet")
    y = df["label_churn_14d"].astype(int)
    X = df.drop(columns=["userId", "label_churn_14d"])

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df["userId"], test_size=0.25, random_state=42, stratify=y
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"),
            ),
        ]
    )

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = pd.DataFrame(
        {
            "userId": id_test.values,
            "y_true": y_test.values,
            "y_pred": pred,
            "p_churn": proba,
        }
    ).sort_values("p_churn", ascending=False)

    fp = out[(out.y_true == 0) & (out.y_pred == 1)].head(15)
    fn = out[(out.y_true == 1) & (out.y_pred == 0)].sort_values("p_churn").head(15)

    print("Top False Positives (pred churn but actually not):")
    print(fp.to_string(index=False))

    print("\nTop False Negatives (missed churn):")
    print(fn.to_string(index=False))


if __name__ == "__main__":
    main()
