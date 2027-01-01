# SmartGrid vs. SolarSentinel-X Cross-Domain Evaluation

- **Tier Classification Status:** `UNVERIFIED_SKIPPED` (unverified thresholds: `48`)
- **SmartGrid Preprocessed Rows:** `4000` (`3,200` train / `800` test)
- **ESP32 Log Rows (`logs/timeseries_1min_log.csv`):** `94` total, `21` `CRITICAL` missing-sensor rows excluded, `0` non-numeric rows excluded, **`73` valid numeric rows evaluated**

## 1. Cross-Domain Z-Score / IQR & Distribution-Shift Metrics

| Feature Group | SmartGrid Column | ESP32 Column | Mapping | SG Mean ± Std | ESP32 Mean ± Std | ESP32 Z-Pos (Mean) | ESP32 IQR-Pos (Med) | Mean Shift | IQR Shift | KS Stat | Tier Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Temperature (Ambient) | `Temperature Value (°C)` | `DHT22_Temperature` | Direct (°C vs °C) | 32.2392 ± 7.1178 | 29.6671 ± 0.1111 | -0.3614 | -0.2016 | -2.5721 | -12.1065 | 0.582 | `UNVERIFIED_SKIPPED` |
| Temperature (Panel/Derived) | `Temperature Value (°C)` | `DS18B20_Temperature` | Proxy (°C vs °C) | 32.2392 ± 7.1178 | 28.5484 ± 0.0874 | -0.5185 | -0.2938 | -3.6908 | -12.1279 | 0.6332 | `UNVERIFIED_SKIPPED` |
| Humidity | `Humidity Level (%)` | `DHT22_Humidity` | Direct (% vs %) | 59.8042 ± 17.2555 | 62.6644 ± 0.8187 | 0.1658 | 0.1087 | 2.8602 | -27.9331 | 0.5108 | `UNVERIFIED_SKIPPED` |
| Solar / Irradiance | `Solar Irradiance (W/m²)` | `LDR` | Proxy (W/m² vs ADC 0-4095) | 500.6367 ± 291.0473 | 882.5342 ± 73.5566 | 1.3121 | 0.7401 | 381.8976 | -498.272 | 0.8395 | `UNVERIFIED_SKIPPED` |
| Current | `Current Magnitude (A)` | `Solar_Current` | Proxy (AC A vs DC A) | 14.8564 ± 4.935 | 0.0003 ± 0.0004 | -3.0104 | -2.1615 | -14.8561 | -6.8546 | 1.0 | `UNVERIFIED_SKIPPED` |
| Power | `Active Power (kW)` | `Solar_Power` | Proxy (AC kW vs DC W) | 2.9091 ± 1.0241 | 0.0 ± 0.0 | -2.8408 | -2.0631 | -2.9091 | -1.3915 | 1.0 | `UNVERIFIED_SKIPPED` |

## 2. Real ESP32 Hardware Anomalies (Separate from Cross-Domain Gaps)

| Observed Hardware / Telemetry Anomaly | Affected Rows | Share (%) | Observed Range / Detail |
|---|---:|---:|---|
| INA219 Battery_Current Negative Saturation (<= -3.19 A) | 72 | 98.63% | min=-3.2000 A, median=-3.2000 A |
| Zero Solar_Power Readings (== 0.0 W) | 73 | 100.0% | max=0.0000 W |
| Low Battery_Voltage Readings (< 3.0 V) | 72 | 98.63% | min=1.5680 V, max=12.2000 V |

## 3. Cross-Domain Structural Gaps (For IEEE / Scopus Discussion)

- **Absent Battery Telemetry:** `Battery_Voltage`, `Battery_Current`, and `Battery_Power` have no counterpart in `SmartGrid_FL_Final_Dataset.csv` and cannot be evaluated via SmartGrid thresholds.
- **Scale & Physical Domain Mismatch:** `Solar_Power` (DC micro-PV in W) vs. `Active Power (kW)` (AC grid in kW) and `LDR` (ADC `0–4095`) vs. `Solar Irradiance (W/m²)` produce `KS ≈ 1.0`, confirming the two datasets occupy non-overlapping physical regimes.
- **Direct Environmental Overlap:** `DHT22_Temperature` (`~29.7 °C`) and `DHT22_Humidity` (`~62.7%`) sit close to the SmartGrid train centers (`Z = -0.37` and `+0.16`), though narrow indoor/bench variance still yields high KS distance.
