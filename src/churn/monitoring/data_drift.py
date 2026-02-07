from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_DATA = Path("data/processed/dataset_full_v2.parquet")
REPORT_DIR = Path("reports/monitoring")
BASELINE_STATS = REPORT_DIR / "baseline_stats.json"
DRIFT_REPORT = REPORT_DIR / "drift_report.json"

FEATURE_COLS = [
    "n_events_30d",
    "n_sessions_30d",
    "n_active_days_30d",
    "n_nextsong_30d",
    "n_thumbsup_30d",
    "n_thumbsdown_30d",
    "n_ads_30d",
    "n_addfriend_30d",
    "n_addplaylist_30d",
    "n_unique_artists_30d",
    "n_unique_songs_30d",
    "total_listen_secs_30d",
    "avg_song_len_30d",
    "n_downgrade_intent_7d",
    "n_cancel_7d",
    "thumbs_up_rate",
    "thumbs_down_rate",
    "ads_rate",
]

LABEL_COL = "label_churn_14d"


@dataclass
class PSIResult:
    psi: float
    bins: int
    baseline_n: int
    current_n: int


def _to_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


def compute_psi(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) for numeric distributions.

    Interpretation (rule of thumb):
    - PSI < 0.10  : stable
    - 0.10–0.25   : moderate drift
    - > 0.25      : significant drift
    """
    b = _to_float_series(baseline).dropna()
    c = _to_float_series(current).dropna()

    if len(b) < 10 or len(c) < 10:
        return float("nan")

    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(b, qs))
    if len(edges) < 3:
        return float("nan")

    b_counts, _ = np.histogram(b, bins=edges)
    c_counts, _ = np.histogram(c, bins=edges)

    b_perc = b_counts / max(1, b_counts.sum())
    c_perc = c_counts / max(1, c_counts.sum())

    eps = 1e-6
    b_perc = np.clip(b_perc, eps, 1)
    c_perc = np.clip(c_perc, eps, 1)

    psi = np.sum((c_perc - b_perc) * np.log(c_perc / b_perc))
    return float(psi)


def build_baseline_stats(dataset_path: Path = BASELINE_DATA) -> None:
    df = pd.read_parquet(dataset_path)
    stats = {
        "dataset": str(dataset_path),
        "n_rows": int(df.shape[0]),
        "label_rate": float(df[LABEL_COL].mean()),
        "feature_cols": FEATURE_COLS,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Saved baseline stats: {BASELINE_STATS}")


def run_drift_check(
    current_dataset: Path,
    baseline_dataset: Path = BASELINE_DATA,
    psi_bins: int = 10,
) -> None:
    base = pd.read_parquet(baseline_dataset)
    cur = pd.read_parquet(current_dataset)

    results: dict[str, dict] = {}
    drifted: list[str] = []

    for col in FEATURE_COLS:
        psi = compute_psi(base[col], cur[col], bins=psi_bins)
        results[col] = {
            "psi": psi,
            "bins": psi_bins,
            "baseline_n": int(base[col].notna().sum()),
            "current_n": int(cur[col].notna().sum()),
        }
        if not np.isnan(psi) and psi >= 0.25:
            drifted.append(col)

    report = {
        "baseline_dataset": str(baseline_dataset),
        "current_dataset": str(current_dataset),
        "baseline_rows": int(base.shape[0]),
        "current_rows": int(cur.shape[0]),
        "baseline_label_rate": float(base[LABEL_COL].mean()),
        "current_label_rate": float(cur[LABEL_COL].mean()),
        "psi_thresholds": {"moderate": 0.10, "significant": 0.25},
        "drifted_features": drifted,
        "feature_psi": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Saved drift report: {DRIFT_REPORT}")

    if drifted:
        print("⚠️ Significant drift detected in:", ", ".join(drifted))
    else:
        print("✅ No significant drift detected (PSI < 0.25)")


def main() -> None:
    """
    Usage:
      python -m src.churn.monitoring.data_drift baseline
      python -m src.churn.monitoring.data_drift check <current_dataset.parquet>
    """
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: baseline | check <current_dataset.parquet>")

    cmd = sys.argv[1].lower().strip()

    if cmd == "baseline":
        build_baseline_stats()
        return

    if cmd == "check":
        if len(sys.argv) < 3:
            raise SystemExit("Usage: check <current_dataset.parquet>")
        cur = Path(sys.argv[2])
        run_drift_check(cur)
        return

    raise SystemExit("Unknown command. Use: baseline | check <current_dataset.parquet>")


if __name__ == "__main__":
    main()
