from __future__ import annotations

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_OUT = PROJECT_ROOT / "data" / "processed" / "dataset_full_v2.parquet"
MODEL_OUT = PROJECT_ROOT / "models" / "baseline_logreg.joblib"


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def main() -> None:
    """
    Periodic retraining pipeline:
    1) Rebuild dataset (full v2) from raw logs
    2) Train baseline (logs to MLflow if enabled)
    3) Export a Docker-friendly model artifact to models/
    """
    run(["python", "-m", "src.churn.data.build_dataset_full_v2"])
    if not DATASET_OUT.exists():
        raise FileNotFoundError(f"Dataset not found after build: {DATASET_OUT}")

    run(["python", "-m", "src.churn.models.train_baseline", str(DATASET_OUT)])
    run(["python", "-m", "src.churn.models.export_model"])

    if not MODEL_OUT.exists():
        raise FileNotFoundError(f"Model not found after export: {MODEL_OUT}")

    print("\n✅ Retrain pipeline complete.")
    print(f"✅ Dataset: {DATASET_OUT}")
    print(f"✅ Model  : {MODEL_OUT}")


if __name__ == "__main__":
    main()
