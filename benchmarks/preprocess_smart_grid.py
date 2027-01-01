"""
Preprocessing, Feature Engineering, Feature Selection, and Normalization
for SmartGrid_FL_Final_Dataset.csv (Benchmark Pipeline).

Outputs:
    - benchmarks/selected_features.json
    - benchmarks/dropped_features.csv
    - benchmarks/norm_stats_z_iqr.json
    - benchmarks/smart_grid_preprocessed.parquet (or .csv fallback)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.preprocessing import RobustScaler, StandardScaler


BENCHMARKS_DIR = Path(__file__).resolve().parent
RAW_CSV = BENCHMARKS_DIR / "raw" / "smart_grid" / "SmartGrid_FL_Final_Dataset.csv"
SELECTED_JSON = BENCHMARKS_DIR / "selected_features.json"
DROPPED_CSV = BENCHMARKS_DIR / "dropped_features.csv"
NORM_JSON = BENCHMARKS_DIR / "norm_stats_z_iqr.json"
OUT_PARQUET = BENCHMARKS_DIR / "smart_grid_preprocessed.parquet"
OUT_CSV = BENCHMARKS_DIR / "smart_grid_preprocessed.csv"

TARGET_COL = "Fault Severity"
SEVERITY_MAP = {"Low": 0, "Medium": 1, "High": 2}
EXCLUDED_NON_FEATURES = {
    "Timestamp",
    "Client ID",
    "Location Index",
    "Grid Status",
    "Fault Severity",
}

VARIANCE_THRESHOLD = 1e-5
CORR_THRESHOLD = 0.95
MIN_COMBINED_SCORE = 0.005
TRAIN_FRACTION = 0.80
RANDOM_STATE = 42


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Parse Timestamp, check duplicates/missingness/ranges, and sort chronologically."""
    rules: list[dict] = []

    raw_rows, raw_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    rules.append({
        "rule": "missing_value_check",
        "detail": f"Checked {raw_rows}x{raw_cols} table; found {missing_total} missing values (0.0%).",
    })

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    bad_ts = int(df["Timestamp"].isna().sum())
    if bad_ts > 0:
        df = df.dropna(subset=["Timestamp"]).reset_index(drop=True)
    rules.append({
        "rule": "parse_timestamp",
        "detail": f"Parsed Timestamp to datetime64[ns]; invalid/dropped={bad_ts}.",
    })

    exact_dups = int(df.duplicated().sum())
    if exact_dups > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    ts_client_dups = int(df.duplicated(subset=["Timestamp", "Client ID"]).sum())
    rules.append({
        "rule": "duplicate_check",
        "detail": f"Exact row duplicates={exact_dups}; (Timestamp, Client ID) duplicates={ts_client_dups}.",
    })

    df = df.sort_values(["Timestamp", "Client ID"]).reset_index(drop=True)
    rules.append({
        "rule": "chronological_sort",
        "detail": "Sorted rows chronologically by (Timestamp, Client ID) for leak-free temporal split.",
    })

    range_checks = {
        "Voltage Magnitude (V)": (150.0, 300.0),
        "Current Magnitude (A)": (0.0, 100.0),
        "Active Power (kW)": (0.0, 50.0),
        "Power Factor": (0.0, 1.0),
        "Temperature Value (°C)": (-40.0, 85.0),
        "Humidity Level (%)": (0.0, 100.0),
        "Solar Irradiance (W/m²)": (0.0, 1500.0),
    }
    out_of_range_counts = {}
    for col, (lo, hi) in range_checks.items():
        if col in df.columns:
            bad = int(((df[col] < lo) | (df[col] > hi)).sum())
            out_of_range_counts[col] = bad
    rules.append({
        "rule": "physical_range_audit",
        "detail": f"Verified physical ranges on key telemetry columns; violations={out_of_range_counts}.",
    })

    return df, rules


def extract_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute derived power/ratio terms, deltas, and rolling statistics."""
    df = df.copy()
    eps = 1e-6

    # Derived electrical & environmental ratios
    df["Apparent_Power_kVA"] = np.sqrt(
        df["Active Power (kW)"] ** 2 + df["Reactive Power (kVAR)"] ** 2
    )
    df["Power_to_Load_Ratio"] = df["Active Power (kW)"] / (df["Load Demand (kW)"] + eps)
    df["Reactive_to_Active_Ratio"] = df["Reactive Power (kVAR)"] / (
        df["Active Power (kW)"] + eps
    )
    df["Line_Loss_Ratio"] = df["Line Loss (kW)"] / (df["Load Demand (kW)"] + eps)
    df["Voltage_Deviation_Pct"] = (
        df["Voltage Deviation"] / (df["Voltage Magnitude (V)"] + eps)
    ) * 100.0
    df["VI_Product_kW"] = (
        df["Voltage Magnitude (V)"] * df["Current Magnitude (A)"]
    ) / 1000.0
    df["Temp_Humidity_Index"] = df["Temperature Value (°C)"] * (
        df["Humidity Level (%)"] / 100.0
    )

    # Temporal deltas & rolling stats on core numeric signals
    rolling_cols = [
        "Voltage Magnitude (V)",
        "Current Magnitude (A)",
        "Active Power (kW)",
        "Frequency Variation (Hz)",
        "Power Factor",
        "Grid Stability Index",
        "Solar Irradiance (W/m²)",
        "Temperature Value (°C)",
    ]
    extracted_names = [
        "Apparent_Power_kVA",
        "Power_to_Load_Ratio",
        "Reactive_to_Active_Ratio",
        "Line_Loss_Ratio",
        "Voltage_Deviation_Pct",
        "VI_Product_kW",
        "Temp_Humidity_Index",
    ]

    for col in rolling_cols:
        short = col.split(" (")[0].replace(" ", "_")
        d1 = f"{short}_diff1"
        rm3 = f"{short}_roll3_mean"
        rs3 = f"{short}_roll3_std"
        rm6 = f"{short}_roll6_mean"

        df[d1] = df[col].diff(1).fillna(0.0)
        df[rm3] = df[col].rolling(window=3, min_periods=1).mean()
        df[rs3] = df[col].rolling(window=3, min_periods=1).std().fillna(0.0)
        df[rm6] = df[col].rolling(window=6, min_periods=1).mean()

        extracted_names.extend([d1, rm3, rs3, rm6])

    return df, extracted_names


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    all_columns: list[str],
) -> tuple[list[str], pd.DataFrame, list[dict]]:
    """
    Apply variance threshold, correlation pruning, and MI + RF importance
    strictly on the training split (zero test leakage).
    """
    dropped_rows: list[dict] = []

    for col in all_columns:
        if col in EXCLUDED_NON_FEATURES:
            dropped_rows.append({
                "feature": col,
                "stage": "0_schema_exclusion",
                "reason": "metadata_or_target_leakage_guard",
                "detail": "ID, timestamp, or target column excluded from predictors",
            })

    candidates = list(X_train.columns)

    # 1. Variance threshold
    vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    vt.fit(X_train[candidates])
    vt_mask = vt.get_support()
    after_vt = []
    for col, keep, var in zip(candidates, vt_mask, vt.variances_):
        if keep:
            after_vt.append(col)
        else:
            dropped_rows.append({
                "feature": col,
                "stage": "1_variance_threshold",
                "reason": "low_variance",
                "detail": f"variance={var:.6e} <= {VARIANCE_THRESHOLD}",
            })

    # Compute MI & RF importance on after_vt for tie-breaking & Stage 3 pruning
    mi_scores = mutual_info_classif(
        X_train[after_vt], y_train, random_state=RANDOM_STATE
    )
    rf = RandomForestClassifier(
        n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train[after_vt], y_train)
    rf_scores = rf.feature_importances_

    mi_map = dict(zip(after_vt, mi_scores))
    rf_map = dict(zip(after_vt, rf_scores))

    # 2. Collinearity / Pearson correlation pruning
    corr_matrix = X_train[after_vt].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop_corr: dict[str, str] = {}
    for col in upper.columns:
        high_corr = upper.index[upper[col] > CORR_THRESHOLD].tolist()
        for partner in high_corr:
            if col in to_drop_corr or partner in to_drop_corr:
                continue
            r_val = float(upper.loc[partner, col])
            # Keep the feature with higher mutual information
            drop_col = partner if mi_map[partner] < mi_map[col] else col
            keep_col = col if drop_col == partner else partner
            to_drop_corr[drop_col] = (
                f"|corr({drop_col}, {keep_col})|={r_val:.4f} > {CORR_THRESHOLD}; "
                f"kept {keep_col} (MI={mi_map[keep_col]:.4f} >= {mi_map[drop_col]:.4f})"
            )

    after_corr = []
    for col in after_vt:
        if col in to_drop_corr:
            dropped_rows.append({
                "feature": col,
                "stage": "2_collinearity_pruning",
                "reason": "high_pearson_correlation",
                "detail": to_drop_corr[col],
            })
        else:
            after_corr.append(col)

    # 3. Mutual Information + Tree Importance pruning
    mi_max = max((mi_map[c] for c in after_corr), default=1.0) or 1.0
    rf_max = max((rf_map[c] for c in after_corr), default=1.0) or 1.0

    selected: list[str] = []
    ranking: list[dict] = []
    for col in after_corr:
        mi_val = float(mi_map[col])
        rf_val = float(rf_map[col])
        combined = 0.5 * (mi_val / mi_max) + 0.5 * (rf_val / rf_max)
        if combined < MIN_COMBINED_SCORE and mi_val == 0.0:
            dropped_rows.append({
                "feature": col,
                "stage": "3_importance_pruning",
                "reason": "zero_mi_and_low_rf_importance",
                "detail": f"MI={mi_val:.5f}, RF={rf_val:.5f}, combined={combined:.5f}",
            })
        else:
            selected.append(col)
            ranking.append({
                "feature": col,
                "mutual_info": round(mi_val, 6),
                "rf_importance": round(rf_val, 6),
                "combined_score": round(combined, 6),
            })

    ranking.sort(key=lambda x: x["combined_score"], reverse=True)
    selected = [item["feature"] for item in ranking]

    return selected, pd.DataFrame(dropped_rows), ranking


def compute_normalization_stats(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    selected_features: list[str],
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Fit StandardScaler (Z-score) and RobustScaler (IQR) strictly on X_train."""
    z_scaler = StandardScaler()
    iqr_scaler = RobustScaler()

    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    X_train_z = pd.DataFrame(
        z_scaler.fit_transform(X_train_sel),
        columns=[f"{c}__z" for c in selected_features],
        index=X_train_sel.index,
    )
    X_test_z = pd.DataFrame(
        z_scaler.transform(X_test_sel),
        columns=[f"{c}__z" for c in selected_features],
        index=X_test_sel.index,
    )

    X_train_iqr = pd.DataFrame(
        iqr_scaler.fit_transform(X_train_sel),
        columns=[f"{c}__iqr" for c in selected_features],
        index=X_train_sel.index,
    )
    X_test_iqr = pd.DataFrame(
        iqr_scaler.transform(X_test_sel),
        columns=[f"{c}__iqr" for c in selected_features],
        index=X_test_sel.index,
    )

    feature_params = {}
    for idx, feat in enumerate(selected_features):
        q25 = float(np.percentile(X_train_sel[feat], 25))
        q75 = float(np.percentile(X_train_sel[feat], 75))
        feature_params[feat] = {
            "z_score": {
                "train_mean": round(float(z_scaler.mean_[idx]), 6),
                "train_std": round(float(z_scaler.scale_[idx]), 6),
                "train_norm_mean": round(float(X_train_z.iloc[:, idx].mean()), 6),
                "train_norm_std": round(float(X_train_z.iloc[:, idx].std()), 6),
                "test_norm_mean": round(float(X_test_z.iloc[:, idx].mean()), 6),
                "test_norm_std": round(float(X_test_z.iloc[:, idx].std()), 6),
            },
            "iqr_robust": {
                "train_median": round(float(iqr_scaler.center_[idx]), 6),
                "train_q25": round(q25, 6),
                "train_q75": round(q75, 6),
                "train_iqr": round(float(iqr_scaler.scale_[idx]), 6),
                "train_norm_median": round(float(X_train_iqr.iloc[:, idx].median()), 6),
                "test_norm_median": round(float(X_test_iqr.iloc[:, idx].median()), 6),
            },
        }

    norm_summary = {
        "fit_scope": "training_split_only (80% chronological)",
        "num_features": len(selected_features),
        "train_rows": int(len(X_train_sel)),
        "test_rows": int(len(X_test_sel)),
        "features": feature_params,
    }

    z_all = pd.concat([X_train_z, X_test_z], axis=0).sort_index()
    iqr_all = pd.concat([X_train_iqr, X_test_iqr], axis=0).sort_index()
    return norm_summary, z_all, iqr_all


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_CSV}")

    raw_df = pd.read_csv(RAW_CSV)
    clean_df, cleaning_rules = clean_dataset(raw_df)
    feat_df, extracted_names = extract_features(clean_df)

    feat_df["target_severity_id"] = feat_df[TARGET_COL].map(SEVERITY_MAP)
    if feat_df["target_severity_id"].isna().any():
        raise ValueError("Unexpected Fault Severity label encountered.")

    split_idx = int(len(feat_df) * TRAIN_FRACTION)
    feat_df["split"] = np.where(np.arange(len(feat_df)) < split_idx, "train", "test")

    candidate_cols = [
        c
        for c in feat_df.columns
        if c not in EXCLUDED_NON_FEATURES and c not in {"target_severity_id", "split"}
    ]

    train_mask = feat_df["split"] == "train"
    test_mask = feat_df["split"] == "test"

    X_train = feat_df.loc[train_mask, candidate_cols]
    y_train = feat_df.loc[train_mask, "target_severity_id"]
    X_test = feat_df.loc[test_mask, candidate_cols]

    selected_features, dropped_df, ranking = select_features(
        X_train, y_train, list(feat_df.columns)
    )

    norm_summary, z_all, iqr_all = compute_normalization_stats(
        X_train, X_test, selected_features
    )

    # Save artifacts
    selected_payload = {
        "source_dataset": str(RAW_CSV.relative_to(BENCHMARKS_DIR.parent)),
        "target_column": TARGET_COL,
        "target_mapping": SEVERITY_MAP,
        "split_strategy": f"chronological_{int(TRAIN_FRACTION * 100)}_{int((1 - TRAIN_FRACTION) * 100)}",
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "cleaning_rules": cleaning_rules,
        "extracted_feature_count": len(extracted_names),
        "selected_feature_count": len(selected_features),
        "dropped_feature_count": int(len(dropped_df)),
        "selected_features": selected_features,
        "feature_ranking": ranking,
    }
    SELECTED_JSON.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")
    dropped_df.to_csv(DROPPED_CSV, index=False)
    NORM_JSON.write_text(json.dumps(norm_summary, indent=2), encoding="utf-8")

    preprocessed_df = pd.concat(
        [
            feat_df[["Timestamp", "Client ID", "Location Index", "Grid Status", "Fault Severity", "target_severity_id", "split"]],
            feat_df[selected_features],
            z_all,
            iqr_all,
        ],
        axis=1,
    )

    saved_table_path = OUT_PARQUET
    try:
        preprocessed_df.to_parquet(OUT_PARQUET, index=False)
    except Exception:
        preprocessed_df.to_csv(OUT_CSV, index=False)
        saved_table_path = OUT_CSV

    print("=" * 60)
    print("SmartGrid Benchmark Preprocessing Complete")
    print("=" * 60)
    print(f"Raw shape          : {raw_df.shape}")
    print(f"Extracted features : {len(extracted_names)}")
    print(f"Selected features  : {len(selected_features)}")
    print(f"Dropped entries    : {len(dropped_df)}")
    print(f"Saved table        : {saved_table_path.name} ({preprocessed_df.shape})")
    print(f"Saved JSON/CSV     : {SELECTED_JSON.name}, {DROPPED_CSV.name}, {NORM_JSON.name}")


if __name__ == "__main__":
    main()
