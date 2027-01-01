"""
Retrain RF, Autoencoder, and LSTM on the 697-row extended dataset using
leak-free splits (no sequence leakage across REAL_300 and EXTENDED_CRITERIA_397),
and save companion Z-score/IQR metadata + dual 300-vs-697 comparison report
without overwriting the 300-row baseline artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM


PROJECT_ROOT = Path(__file__).resolve().parents[0]
DATASET_697 = PROJECT_ROOT / "dataset" / "real_training" / "real_sensor_dataset_697_extended.csv"
EXTENSION_SUMMARY = PROJECT_ROOT / "dataset" / "extension_697_summary.json"
RECONCILED_SUMMARY = PROJECT_ROOT / "dataset" / "reconciliation_summary.json"
OUT_DIR = PROJECT_ROOT / "models" / "extended_697"

FEATURES = [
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
RANDOM_STATE = 42
SEQ_LEN = 10


def build_origin_isolated_sequences(
    df: pd.DataFrame,
    scaler: StandardScaler,
    encoder: LabelEncoder,
    real_rows: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding sequences strictly within each origin block (index-based)
    so no sequence crosses between REAL_300 and EXTENDED_CRITERIA_397 or train/test.
    """
    X_tr_seqs, y_tr_seqs = [], []
    X_te_seqs, y_te_seqs = [], []

    blocks = [df.iloc[:real_rows].reset_index(drop=True), df.iloc[real_rows:].reset_index(drop=True)]
    for sub in blocks:
        split_idx = int(len(sub) * 0.80)
        for part, x_buf, y_buf in (
            (sub.iloc[:split_idx], X_tr_seqs, y_tr_seqs),
            (sub.iloc[split_idx:], X_te_seqs, y_te_seqs),
        ):
            if len(part) < SEQ_LEN:
                continue
            X_scaled = scaler.transform(part[FEATURES])
            y_enc = encoder.transform(part["label"])
            for i in range(len(part) - SEQ_LEN + 1):
                x_buf.append(X_scaled[i : i + SEQ_LEN])
                y_buf.append(y_enc[i + SEQ_LEN - 1])

    return (
        np.asarray(X_tr_seqs, dtype=np.float32),
        np.asarray(y_tr_seqs, dtype=np.int64),
        np.asarray(X_te_seqs, dtype=np.float32),
        np.asarray(y_te_seqs, dtype=np.int64),
    )


def main() -> None:
    if not DATASET_697.exists():
        raise FileNotFoundError(
            f"Extended dataset not found: {DATASET_697}. "
            "Run `python dataset/extend_real_dataset_697.py` to regenerate it if needed."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_697)

    ext_summary = {}
    if EXTENSION_SUMMARY.exists():
        ext_summary = json.loads(EXTENSION_SUMMARY.read_text(encoding="utf-8"))
    real_rows = int(ext_summary.get("real_rows", 300))

    X = df[FEATURES]
    y = df["label"].astype(str)
    origin_tags = np.where(np.arange(len(df)) < real_rows, "REAL_300", "EXTENDED_CRITERIA_397")
    strat_key = pd.Series(origin_tags, index=df.index) + "__" + y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=strat_key
    )

    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    z_scaler = StandardScaler().fit(X_train)
    iqr_scaler = RobustScaler().fit(X_train)

    X_train_z = z_scaler.transform(X_train)
    X_test_z = z_scaler.transform(X_test)

    # Save Z-score & IQR metadata
    norm_stats = {
        "dataset": str(DATASET_697.relative_to(PROJECT_ROOT)),
        "fit_scope": "80% origin-stratified train split (557/697)",
        "features": {
            f: {
                "z_mean": round(float(z_scaler.mean_[i]), 6),
                "z_std": round(float(z_scaler.scale_[i]), 6),
                "iqr_median": round(float(iqr_scaler.center_[i]), 6),
                "iqr_scale": round(float(iqr_scaler.scale_[i]), 6),
            }
            for i, f in enumerate(FEATURES)
        },
    }
    (OUT_DIR / "norm_stats_z_iqr_697.json").write_text(
        json.dumps(norm_stats, indent=2), encoding="utf-8"
    )

    # 1. Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train_z, y_train_enc)
    rf_pred = rf.predict(X_test_z)
    rf_metrics = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test_enc, rf_pred)), 4),
        "precision_macro": round(float(precision_score(y_test_enc, rf_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_test_enc, rf_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_test_enc, rf_pred, average="macro")), 4),
    }
    joblib.dump(rf, OUT_DIR / "rf_extended_697.pkl")

    # 2. Autoencoder (fit strictly on Healthy rows in X_train)
    healthy_mask_tr = y_train == "Healthy"
    X_train_healthy = X_train_z[healthy_mask_tr.to_numpy()]

    ae = Sequential([
        Input(shape=(len(FEATURES),)),
        Dense(16, activation="relu"),
        Dense(8, activation="relu"),
        Dense(16, activation="relu"),
        Dense(len(FEATURES), activation="linear"),
    ])
    ae.compile(optimizer="adam", loss="mse")
    ae.fit(
        X_train_healthy,
        X_train_healthy,
        epochs=40,
        batch_size=16,
        verbose=0,
    )
    train_recon = np.mean(np.square(X_train_healthy - ae.predict(X_train_healthy, verbose=0)), axis=1)
    ae_threshold = float(np.mean(train_recon) + 2.0 * np.std(train_recon))

    test_recon = np.mean(np.square(X_test_z - ae.predict(X_test_z, verbose=0)), axis=1)
    test_anom = test_recon > ae_threshold
    actual_non_healthy = (y_test != "Healthy").to_numpy()
    ae_metrics = {
        "healthy_train_samples": int(len(X_train_healthy)),
        "test_samples": int(len(X_test_z)),
        "threshold": round(ae_threshold, 6),
        "test_anomaly_rate_pct": round(float(100.0 * np.mean(test_anom)), 2),
        "detection_accuracy_vs_non_healthy": round(
            float(accuracy_score(actual_non_healthy, test_anom)), 4
        ),
        "test_recon_mean": round(float(np.mean(test_recon)), 6),
        "test_recon_std": round(float(np.std(test_recon)), 6),
    }
    ae.save(OUT_DIR / "ae_extended_697.keras")

    # 3. LSTM (origin-isolated sequences)
    X_seq_tr, y_seq_tr, X_seq_te, y_seq_te = build_origin_isolated_sequences(
        df, z_scaler, encoder, real_rows=real_rows
    )
    lstm_model = Sequential([
        Input(shape=(SEQ_LEN, len(FEATURES))),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(len(encoder.classes_), activation="softmax"),
    ])
    lstm_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    lstm_model.fit(
        X_seq_tr,
        y_seq_tr,
        epochs=25,
        batch_size=16,
        validation_split=0.15,
        verbose=0,
    )
    lstm_loss, lstm_acc = lstm_model.evaluate(X_seq_te, y_seq_te, verbose=0)
    lstm_pred = np.argmax(lstm_model.predict(X_seq_te, verbose=0), axis=1)
    lstm_metrics = {
        "train_sequences": int(len(X_seq_tr)),
        "test_sequences": int(len(X_seq_te)),
        "test_loss": round(float(lstm_loss), 4),
        "test_accuracy": round(float(lstm_acc), 4),
        "test_f1_macro": round(float(f1_score(y_seq_te, lstm_pred, average="macro")), 4),
    }
    lstm_model.save(OUT_DIR / "lstm_extended_697.keras")

    reconciled_summary = {}
    if RECONCILED_SUMMARY.exists():
        reconciled_summary = json.loads(RECONCILED_SUMMARY.read_text(encoding="utf-8"))

    report = {
        "baseline_300": {
            "total_rows": 300,
            "agreed_count": reconciled_summary.get("agreed_count", 153),
            "mismatch_count": reconciled_summary.get("mismatch_count", 147),
            "random_forest": {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
            "lstm": {"test_loss": 0.0006, "test_accuracy": 1.0},
            "autoencoder": {"normal_samples": 96, "anomalous_samples": 204, "anomaly_rate_pct": 68.0},
        },
        "extended_697": {
            "total_rows": int(len(df)),
            "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
            "origin_counts": {
                "REAL_300": int(real_rows),
                "EXTENDED_CRITERIA_397": int(len(df) - real_rows),
            },
            "random_forest": rf_metrics,
            "lstm": lstm_metrics,
            "autoencoder": ae_metrics,
        },
    }
    (OUT_DIR / "comparison_report_300_vs_697.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
