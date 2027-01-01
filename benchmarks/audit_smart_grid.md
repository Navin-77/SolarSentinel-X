# SmartGrid FL Final Dataset Audit (`SmartGrid_FL_Final_Dataset.csv`)

- **Requested Path:** `benchmarks/raw/smart_grid/SmartGrid_FL_Final_Dataset.csv` *(not yet copied into workspace; audited from `c:\Users\LENOVO\Downloads\archive (1)\SmartGrid_FL_Final_Dataset.csv`)*
- **Dimensions:** `4,000` rows × `22` columns
- **Missingness:** `0` missing values (`0.00%`) across all `22` columns

---

## 1. Schema, Data Types, Missingness, and Numeric Ranges

| Column | Dtype | Missing | Min | Mean | Max |
|---|---|---:|---:|---:|---:|
| `Voltage Magnitude (V)` | `float64` | 0 (0.0%) | 200.0000 | 230.1871 | 260.0000 |
| `Current Magnitude (A)` | `float64` | 0 (0.0%) | 5.0000 | 14.9210 | 32.6453 |
| `Active Power (kW)` | `float64` | 0 (0.0%) | 0.7489 | 2.9195 | 7.0089 |
| `Reactive Power (kVAR)` | `float64` | 0 (0.0%) | 0.0399 | 1.6882 | 5.0297 |
| `Load Demand (kW)` | `float64` | 0 (0.0%) | 50.1136 | 277.8661 | 499.9662 |
| `Frequency Variation (Hz)` | `float64` | 0 (0.0%) | -1.0906 | 0.0066 | 1.3437 |
| `Power Factor` | `float64` | 0 (0.0%) | 0.7000 | 0.8502 | 0.9999 |
| `Energy Consumption (kWh)` | `float64` | 0 (0.0%) | 10.1091 | 503.8295 | 999.6024 |
| `Temperature Value (°C)` | `float64` | 0 (0.0%) | 20.0017 | 32.3071 | 44.9933 |
| `Humidity Level (%)` | `float64` | 0 (0.0%) | 30.0003 | 59.9326 | 89.9874 |
| `Wind Speed (m/s)` | `float64` | 0 (0.0%) | 0.0027 | 7.4574 | 14.9890 |
| `Solar Irradiance (W/m²)` | `float64` | 0 (0.0%) | 0.0167 | 501.4471 | 999.8906 |
| `Timestamp` | `str` | 0 (0.0%) | — | — | — |
| `Location Index` | `int64` | 0 (0.0%) | 1 | 10.3430 | 20 |
| `Grid Stability Index` | `float64` | 0 (0.0%) | 0.0001 | 0.4936 | 1.0000 |
| `Voltage Deviation` | `float64` | 0 (0.0%) | -30.0000 | 0.1871 | 30.0000 |
| `Line Loss (kW)` | `float64` | 0 (0.0%) | 0.5076 | 10.3671 | 19.9969 |
| `Current Imbalance (%)` | `float64` | 0 (0.0%) | 0.0001 | 5.0163 | 9.9994 |
| `Renewable Contribution (%)` | `float64` | 0 (0.0%) | 0.0270 | 50.0333 | 99.9690 |
| `Client ID` | `int64` | 0 (0.0%) | 1 | 5.5525 | 10 |
| `Grid Status` | `str` | 0 (0.0%) | — | — | — |
| `Fault Severity` | `str` | 0 (0.0%) | — | — | — |

### Target Distributions

**`Grid Status` Value Counts (Total = 4,000):**
| `Grid Status` | Count | Share |
|---|---:|---:|
| `Normal` | 1,771 | 44.28% |
| `Grid Failure` | 1,251 | 31.28% |
| `Low Power Factor` | 452 | 11.30% |
| `Overload` | 250 | 6.25% |
| `Frequency Instability` | 198 | 4.95% |
| `Voltage Fault` | 78 | 1.95% |

**`Fault Severity` Value Counts (Total = 4,000):**
| `Fault Severity` | Count | Share |
|---|---:|---:|
| `High` | 1,777 | 44.43% |
| `Low` | 1,771 | 44.28% |
| `Medium` | 452 | 11.30% |

**Cross-Tabulation (`Grid Status` × `Fault Severity`):**
- `Low` (1,771) = `Normal` (1,771)
- `Medium` (452) = `Low Power Factor` (452)
- `High` (1,777) = `Grid Failure` (1,251) + `Overload` (250) + `Frequency Instability` (198) + `Voltage Fault` (78)

---

## 2. Feature Mapping Against SolarSentinel-X (10 Telemetry Features)

| SolarSentinel-X Feature | SmartGrid Column | Mapping Type | Notes / Unit & Scale Gap |
|---|---|---|---|
| `LDR` | `Solar Irradiance (W/m²)` | **Proxy** | Irradiance (`0.02–999.89 W/m²`) is inversely/nonlinearly related to ESP32 ADC LDR counts (`0–4095`). |
| `DHT22_Temperature` | `Temperature Value (°C)` | **Direct** | Ambient temperature in °C (`20.00–44.99 °C`). |
| `DHT22_Humidity` | `Humidity Level (%)` | **Direct** | Relative humidity in % (`30.00–89.99%`). |
| `DS18B20_Temperature` | `Temperature Value (°C)` | **Proxy** | No separate panel-surface temperature sensor exists; `Temperature Value (°C)` is a single ambient proxy (or derived via `0.786428 * T_DHT22 + 5.217375`). |
| `Solar_Voltage` | `Voltage Magnitude (V)` | **Proxy** | Grid AC RMS voltage (`200–260 V`) vs. low-voltage DC solar panel (`0–15 V`). |
| `Solar_Current` | `Current Magnitude (A)` | **Proxy** | Grid AC line current (`5.00–32.65 A`) vs. DC PV current (`-5–10 A` / mA-scale). |
| `Solar_Power` | `Active Power (kW)` | **Proxy** | Grid AC active power in kW (`0.75–7.01 kW`) vs. DC PV power in W (`0–100 W`). |
| `Battery_Voltage` | *None* | **Missing / Unmapped** | Battery-side telemetry is completely absent from this grid dataset. |
| `Battery_Current` | *None* | **Missing / Unmapped** | Battery-side telemetry is completely absent from this grid dataset. |
| `Battery_Power` | *None* | **Missing / Unmapped** | Battery-side telemetry is completely absent from this grid dataset. |

---

## 3. Verdict on Cross-Domain Limitations for IEEE / Scopus Reporting

1. **Not suitable for zero-shot / direct feature-transfer evaluation:** Only 2 of SolarSentinel-X's 10 features (`DHT22_Temperature`, `DHT22_Humidity`) have direct physical equivalents, 5 are cross-domain AC-grid-to-DC-microgrid proxies with 10×–1000× scale differences (`230 V` AC vs. `12 V` DC; `kW` vs. `W`), and **all 3 battery-side features (`Battery_Voltage`, `Battery_Current`, `Battery_Power`) are absent**.
2. **Domain & fault-taxonomy mismatch:** SmartGrid faults (`Low Power Factor`, `Frequency Instability`, `Grid Failure`, `Overload`) reflect AC utility distribution rather than DC PV + battery degradation, shading, or sensor faults.
3. **Recommended IEEE / Scopus usage:** Report `SmartGrid_FL_Final_Dataset.csv` **only as a secondary external architectural/pipeline benchmark** (re-training/evaluating SolarSentinel-X's RF/AE/LSTM + SHAP + Decision Engine methodology on native grid features mapped to 3-class `Fault Severity`: `Low` / `Medium` / `High`), while explicitly stating the missing battery-storage telemetry and AC-vs-DC physical domain gap so reviewers do not misinterpret it as zero-shot PV-battery transfer.
