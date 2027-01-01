import os
import sys
import subprocess
from pathlib import Path
import pandas as pd


# ============================================================
# SolarSentinel-X
# MASTER REAL-DATA RETRAINING PIPELINE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset_697_extended.csv"

SCRIPTS = [
    (
        "Random Forest",
        PROJECT_ROOT / "models" / "random_forest" / "train_random_forest_real.py"
    ),
    (
        "LSTM Sequence Creation",
        PROJECT_ROOT / "models" / "lstm" / "real" / "create_real_sequences.py"
    ),
    (
        "LSTM Training",
        PROJECT_ROOT / "models" / "lstm" / "real" / "train_lstm_real.py"
    ),
    (
        "LSTM Evaluation",
        PROJECT_ROOT / "models" / "lstm" / "real" / "evaluate_lstm_real.py"
    ),
    (
        "Autoencoder Training",
        PROJECT_ROOT / "models" / "autoencoder" / "real" / "train_autoencoder_real.py"
    ),
    (
        "Autoencoder Evaluation",
        PROJECT_ROOT / "models" / "autoencoder" / "real" / "evaluate_autoencoder_real.py"
    ),
]


# ============================================================
# DISPLAY
# ============================================================

def separator():
    print("=" * 75)


def run_script(name, script):
    separator()
    print(f"RUNNING: {name}")
    print(f"SCRIPT : {script}")
    separator()

    if not script.exists():
        print(f"\nERROR: Script not found:")
        print(script)
        return False

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(PROJECT_ROOT)
    )

    if result.returncode != 0:
        print(f"\n❌ {name} FAILED")
        print(f"Return code: {result.returncode}")
        return False

    print(f"\n✅ {name} COMPLETED")
    return True


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset():
    separator()
    print("STEP 1 — VALIDATING REAL SENSOR DATASET")
    separator()

    if not DATASET.exists():
        print("\n❌ Dataset not found:")
        print(DATASET)
        return False

    try:
        df = pd.read_csv(DATASET)
    except Exception as e:
        print("\n❌ Could not read dataset.")
        print(e)
        return False

    required_features = [
        "LDR",
        "DHT22_Temperature",
        "DHT22_Humidity",
        "DS18B20_Temperature",
        "Solar_Voltage",
        "Solar_Current",
        "Solar_Power",
        "Battery_Voltage",
        "Battery_Current",
        "Battery_Power",
    ]
    label_col = "label" if "label" in df.columns else "System_Health"
    if label_col not in df.columns:
        required_features.append("label")

    missing = [col for col in required_features if col not in df.columns]

    if missing:
        print("\n❌ Missing required columns:")
        for col in missing:
            print("   -", col)
        return False

    print(f"\nDataset:")
    print(f"  Path       : {DATASET}")
    print(f"  Rows       : {len(df)}")
    print(f"  Columns    : {len(df.columns)}")

    print("\nClass distribution:")
    print(df[label_col].value_counts().to_dict())

    required_classes = {"Healthy", "Warning", "Critical"}
    actual_classes = set(df[label_col].dropna().unique())

    if not required_classes.issubset(actual_classes):
        print("\n❌ Required health classes are missing.")
        print("Required:", required_classes)
        print("Found   :", actual_classes)
        return False

    numeric_columns = required_features[:10]

    numeric_ok = True

    for column in numeric_columns:
        converted = pd.to_numeric(df[column], errors="coerce")

        if converted.isna().any():
            count = converted.isna().sum()
            print(
                f"\n❌ Non-numeric/invalid values found in "
                f"{column}: {count}"
            )
            numeric_ok = False

    if not numeric_ok:
        return False

    if df[label_col].isna().any():
        print(f"\n❌ Missing {label_col} labels found.")
        return False

    print("\n✅ Dataset validation successful.")
    return True


# ============================================================
# MAIN
# ============================================================

def main():

    separator()
    print("SOLARSENTINEL-X")
    print("MASTER REAL-DATA RETRAINING PIPELINE")
    separator()

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nDataset source:")
    print(DATASET)

    # --------------------------------------------------------
    # Validate dataset before touching any model
    # --------------------------------------------------------

    if not validate_dataset():
        print("\n❌ PIPELINE STOPPED.")
        print("Fix the dataset before retraining.")
        sys.exit(1)

    # --------------------------------------------------------
    # Run training pipeline
    # --------------------------------------------------------

    completed = []

    for name, script in SCRIPTS:

        success = run_script(name, script)

        if not success:
            print("\n" + "=" * 75)
            print("❌ RETRAINING PIPELINE STOPPED")
            print("=" * 75)

            print("\nCompleted before failure:")

            for item in completed:
                print("  ✅", item)

            print("\nFailed:")
            print("  ❌", name)

            sys.exit(1)

        completed.append(name)

    # --------------------------------------------------------
    # Refresh Z-score & IQR scaling metadata (train split)
    # --------------------------------------------------------

    import json
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import RobustScaler, StandardScaler

    df_rec = pd.read_csv(DATASET)
    label_col = "label" if "label" in df_rec.columns else "System_Health"
    feats = [
        "LDR",
        "DHT22_Temperature",
        "DHT22_Humidity",
        "DS18B20_Temperature",
        "Solar_Voltage",
        "Solar_Current",
        "Solar_Power",
        "Battery_Voltage",
        "Battery_Current",
        "Battery_Power",
    ]
    X_tr, _, _, _ = train_test_split(
        df_rec[feats],
        df_rec[label_col],
        test_size=0.20,
        random_state=42,
        stratify=df_rec[label_col],
    )
    zs = StandardScaler().fit(X_tr)
    rs = RobustScaler().fit(X_tr)
    norm_payload = {
        "dataset": str(DATASET.relative_to(PROJECT_ROOT)),
        "fit_scope": f"train_split_80pct_stratified ({len(X_tr)}/{len(df_rec)})",
        "features": {
            f: {
                "z_mean": round(float(zs.mean_[i]), 6),
                "z_std": round(float(zs.scale_[i]), 6),
                "iqr_median": round(float(rs.center_[i]), 6),
                "iqr_scale": round(float(rs.scale_[i]), 6),
            }
            for i, f in enumerate(feats)
        },
    }
    norm_path = PROJECT_ROOT / "models" / "real_norm_stats_z_iqr.json"
    norm_path.write_text(json.dumps(norm_payload, indent=2), encoding="utf-8")
    print(f"\nUpdated scaling metadata: {norm_path}")

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    separator()
    print("🎉 SOLARSENTINEL-X RETRAINING COMPLETE")
    separator()

    print("\nCompleted stages:")

    for item in completed:
        print("  ✅", item)

    print("\nDataset used:")
    print(DATASET)

    print("\nThe trained models are now updated using")
    print("the current real sensor CSV.")

    print("\nNext step:")
    print("Run the Streamlit dashboard and perform live validation.")

    separator()


if __name__ == "__main__":
    main()