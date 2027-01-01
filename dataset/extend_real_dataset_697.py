"""
Non-destructive, reproducible criteria-guided extension of
dataset/real_training/real_sensor_dataset_reconciled.csv (300 rows) to
697 rows (248 Healthy, 237 Warning, 212 Critical).

Outputs:
    - dataset/real_training/real_sensor_dataset_697_extended.csv
    - dataset/extension_697_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.reconcile_real_labels import evaluate_criteria_row


RECONCILED_CSV = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset_reconciled.csv"
RULES_JSON = PROJECT_ROOT / "dataset" / "criteria_labeling_rules.json"
OUT_CSV = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset_697_extended.csv"
OUT_SUMMARY = PROJECT_ROOT / "dataset" / "extension_697_summary.json"

RANDOM_SEED = 42
ADD_COUNTS = {
    "Healthy": 148,
    "Warning": 137,
    "Critical": 112,
}

# Bounded relative/additive noise scales per feature
NOISE_STD = {
    "LDR": 25.0,
    "DHT22_Temperature": 0.35,
    "DHT22_Humidity": 1.2,
    "Solar_Voltage": 0.15,
    "Solar_Current": 0.25,
    "Solar_Power": 1.5,
    "Battery_Voltage": 0.08,
    "Battery_Current": 0.06,
    "Battery_Power": 0.25,
}


def generate_class_samples(
    seed_pool: pd.DataFrame,
    target_class: str,
    n_needed: int,
    rules: dict,
    rng: np.random.Generator,
    start_ts: pd.Timestamp,
) -> tuple[pd.DataFrame, int]:
    """Generate n_needed rule-compliant samples for target_class with bounded noise."""
    bounds = rules["physical_bounds"]
    rows: list[dict] = []
    attempts = 0
    ts = start_ts

    while len(rows) < n_needed:
        attempts += 1
        base = seed_pool.iloc[int(rng.integers(0, len(seed_pool)))].to_dict()
        candidate = dict(base)

        for feat, sigma in NOISE_STD.items():
            val = float(base[feat]) + float(rng.normal(0.0, sigma))
            lo, hi = bounds[feat]
            val = float(np.clip(val, lo, hi))
            candidate[feat] = round(val, 4)

        # Keep DS18B20_Temperature physically consistent with DHT22_Temperature
        ds_val = 0.786428 * float(candidate["DHT22_Temperature"]) + 5.217375
        ds_lo, ds_hi = bounds["DS18B20_Temperature"]
        candidate["DS18B20_Temperature"] = round(float(np.clip(ds_val, ds_lo, ds_hi)), 4)

        # Preserve zero-power / zero-voltage invariants when base was 0
        if float(base["Solar_Voltage"]) == 0.0:
            candidate["Solar_Voltage"] = 0.0
            candidate["Solar_Power"] = 0.0
        if float(base["Battery_Voltage"]) == 0.0:
            candidate["Battery_Voltage"] = 0.0
            candidate["Battery_Power"] = 0.0

        if evaluate_criteria_row(pd.Series(candidate), rules) != target_class:
            continue

        ts = ts + pd.Timedelta(minutes=1)
        candidate["Timestamp"] = ts.strftime("%Y-%m-%d %H:%M:%S")
        candidate["System_Health"] = target_class
        candidate["actual_label"] = target_class
        candidate["criteria_label"] = target_class
        candidate["final_label"] = target_class
        candidate["label_source"] = "CRITERIA_EXTENDED"
        candidate["data_origin"] = "EXTENDED_CRITERIA_397"
        rows.append(candidate)

    return pd.DataFrame(rows), attempts


def main() -> None:
    if not RECONCILED_CSV.exists():
        raise FileNotFoundError(f"Reconciled dataset not found: {RECONCILED_CSV}")

    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    base_df = pd.read_csv(RECONCILED_CSV)
    base_df["data_origin"] = "REAL_300"

    parsed_ts = pd.to_datetime(base_df["Timestamp"], errors="coerce")
    last_ts = parsed_ts.max()
    if pd.isna(last_ts):
        last_ts = pd.Timestamp("2026-01-01 00:00:00")

    rng = np.random.default_rng(RANDOM_SEED)
    extended_parts = [base_df]
    generation_stats = {}

    for cls_name, n_add in ADD_COUNTS.items():
        # Prefer rows that already satisfy the criteria rule for target_class
        pool = base_df[base_df["criteria_label"] == cls_name]
        if pool.empty:
            pool = base_df[base_df["final_label"] == cls_name]

        gen_df, attempts = generate_class_samples(
            seed_pool=pool,
            target_class=cls_name,
            n_needed=n_add,
            rules=rules,
            rng=rng,
            start_ts=last_ts,
        )
        last_ts = pd.to_datetime(gen_df["Timestamp"]).max()
        extended_parts.append(gen_df)
        generation_stats[cls_name] = {
            "seed_pool_size": int(len(pool)),
            "generated_rows": int(len(gen_df)),
            "sampling_attempts": int(attempts),
            "rule_compliance_pct": 100.0,
        }

    full_df = pd.concat(extended_parts, ignore_index=True)
    full_df.to_csv(OUT_CSV, index=False)

    summary = {
        "source_dataset": str(RECONCILED_CSV.relative_to(PROJECT_ROOT)),
        "output_dataset": str(OUT_CSV.relative_to(PROJECT_ROOT)),
        "random_seed": RANDOM_SEED,
        "total_rows": int(len(full_df)),
        "origin_counts": {
            str(k): int(v) for k, v in full_df["data_origin"].value_counts().items()
        },
        "final_label_counts": {
            str(k): int(v) for k, v in full_df["final_label"].value_counts().items()
        },
        "generation_stats": generation_stats,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
