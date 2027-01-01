"""
Non-destructive label reconciliation for dataset/real_training/real_sensor_dataset.csv.

- Preserves an unmodified snapshot at dataset/real_training/real_sensor_dataset_snapshot.csv.
- Computes criteria_label from dataset/criteria_labeling_rules.json.
- Reconciles per row without overwriting actual_label (System_Health):
    * AGREED if criteria_label == actual_label
    * ACTUAL_PRESERVED_MISMATCH if criteria_label != actual_label (final_label = actual_label)
- Exports dataset/real_training/real_sensor_dataset_reconciled.csv and
  dataset/reconciliation_summary.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset.csv"
SNAPSHOT_DATASET = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset_snapshot.csv"
RECONCILED_DATASET = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset_reconciled.csv"
RULES_JSON = PROJECT_ROOT / "dataset" / "criteria_labeling_rules.json"
SUMMARY_JSON = PROJECT_ROOT / "dataset" / "reconciliation_summary.json"


def evaluate_criteria_row(row: pd.Series, rules: dict) -> str:
    """Compute criteria_label ('Healthy', 'Warning', 'Critical') from explicit rules."""
    bounds = rules["physical_bounds"]
    for feat in rules["features"]:
        try:
            val = float(row[feat])
        except (TypeError, ValueError, KeyError):
            return "Critical"
        if not math.isfinite(val):
            return "Critical"
        lo, hi = bounds[feat]
        if val < lo or val > hi:
            return "Critical"

    ldr = float(row["LDR"])
    dht_t = float(row["DHT22_Temperature"])
    dht_h = float(row["DHT22_Humidity"])
    ds_t = float(row["DS18B20_Temperature"])
    sv = float(row["Solar_Voltage"])
    sp = float(row["Solar_Power"])
    bv = float(row["Battery_Voltage"])
    bc = float(row["Battery_Current"])

    # CRITICAL checks
    if ldr <= 900.0 and sv <= 0.1 and sp <= 0.5:
        return "Critical"
    if dht_t > 45.0 or ds_t > 50.0:
        return "Critical"
    if 0.0 < bv < 3.0:
        return "Critical"

    # WARNING checks
    if ldr <= 1100.0 and 0.1 < sv <= 2.0 and sp <= 10.0:
        return "Warning"
    if dht_t >= 38.0 or ds_t >= 40.0 or dht_h >= 80.0:
        return "Warning"
    if bc <= -0.8:
        return "Warning"

    return "Healthy"


def main() -> None:
    if not RAW_DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATASET}")

    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(RAW_DATASET)

    # Save unmodified snapshot reference
    if not SNAPSHOT_DATASET.exists():
        df.to_csv(SNAPSHOT_DATASET, index=False)

    reconciled = df.copy()
    reconciled["actual_label"] = reconciled["System_Health"].astype(str)
    reconciled["criteria_label"] = reconciled.apply(
        lambda r: evaluate_criteria_row(r, rules), axis=1
    )
    agreed_mask = reconciled["criteria_label"] == reconciled["actual_label"]
    reconciled["final_label"] = reconciled["actual_label"]
    reconciled["label_source"] = agreed_mask.map(
        {True: "AGREED", False: "ACTUAL_PRESERVED_MISMATCH"}
    )

    reconciled.to_csv(RECONCILED_DATASET, index=False)

    summary = {
        "source_dataset": str(RAW_DATASET.relative_to(PROJECT_ROOT)),
        "snapshot_dataset": str(SNAPSHOT_DATASET.relative_to(PROJECT_ROOT)),
        "reconciled_dataset": str(RECONCILED_DATASET.relative_to(PROJECT_ROOT)),
        "total_rows": int(len(reconciled)),
        "agreed_count": int(agreed_mask.sum()),
        "mismatch_count": int((~agreed_mask).sum()),
        "label_source_counts": {
            str(k): int(v)
            for k, v in reconciled["label_source"].value_counts().items()
        },
        "actual_label_counts": {
            str(k): int(v)
            for k, v in reconciled["actual_label"].value_counts().items()
        },
        "criteria_label_counts": {
            str(k): int(v)
            for k, v in reconciled["criteria_label"].value_counts().items()
        },
        "final_label_counts": {
            str(k): int(v)
            for k, v in reconciled["final_label"].value_counts().items()
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
