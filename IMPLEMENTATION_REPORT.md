# SkyGuard AI — implementation report

Generated 2026-12-10T05:30:07.511044+00:00

Implemented and executed locally for Team Nexora, SIH26073. Python 3.11.9 / macOS 15.5 / Apple Silicon arm64. CPU XGBoost, Pandas, NumPy, scikit-learn, Streamlit, Plotly, Requests, Joblib and Pytest; no cloud deployment or deep learning.

## Data

- 78,912 authentic Open-Meteo ERA5 reanalysis rows; 26,304 each for New Delhi, Agartala and Mumbai.
- Complete hourly UTC coverage: 2023-01-01 through 2025-12-31. Dataset CSV: 3,889,335 bytes. No missing values, duplicates, invalid parameter values or hourly gaps.
- Model-based historical meteorology, not raw physical station observations. NOAA source availability was checked; disrupted station access made the permitted fallback practical.
- Per-city/year URLs, requested/returned coordinates, units, timestamps and checksums: data/historical_weather.metadata.json. Original readings are unchanged. Separate injection audits preserve the full original/modified relationship.

## Trained model and measurements

- XGBoost 3.2.0 binary classifier, 150 estimators, depth 5, 62 causal features, validation-selected threshold 0.35.
- Global 70/15/15 chronological split before corruption; clean/corrupt copies remain within partitions. 55,236 / 11,838 / 11,838 original rows. Evaluation: 23,676 rows, including 1,817 modified positives.
- Saved JSON model, feature schema/configuration, checksums, versions, local context profiles, metrics and prediction CSV. Model reload predictions matched.

| System | Accuracy | Precision | Recall | F1 | False positive rate |
|---|---:|---:|---:|---:|---:|
| XGBoost + QC | 97.01% | 91.22% | 67.47% | 77.57% | 0.54% |
| Traditional thresholds | 94.86% | 90.44% | 36.98% | 52.50% | 0.32% |
| Final context policy | 95.56% | 99.74% | 42.27% | 59.37% | 0.01% |

Context abstention: 3.18%. Only PROBABLE SENSOR FAULT counts positive in that binary evaluation; UNCERTAIN counts negative. Higher context precision trades away substantial recall.

## Features delivered

- Six configurable fault types; past-only lags, rolling statistics/MAD, missing/invalid flags, persistence, rates, cyclic time and learned local joint-weather context.
- Four decisions, dynamic explanations, expected ranges, severity/actions, sensor health and global feature importance. Scores are uncalibrated; fault type is a heuristic hypothesis.
- Three operating modes, city/custom coordinates, interactive Plotly charts, simulator buttons, real measured performance, anomaly history and CSV download. Offline historical replay works from local artifacts.

## Executed verification

- Pytest: 33 passed; 0 failures; 0 errors; 0 skipped. Report: reports/pytest_results.xml.
- Dependency imports, pip requirements and pip check passed. Missing macOS libomp was installed and XGBoost execution verified.
- Real downloads, quality checks, cache-only rerun, injection, feature generation, CPU training, held-out evaluation, model save/reload and actual prediction executed.
- Tests exercised causality, disjoint partitions, corrupted raw preservation, all six faults, missing/infinite/invalid values, unknown locations, 55°C with/without context, API failures, verified stale cache, current future exclusion, offline network denial, health and saved-metric recomputation.
- Streamlit AppTest exercised all scenario presets, Inject Anomaly, Run Detection, Reset Simulation, date/hour progression, cities, current-weather refresh, custom coordinates, current-source simulation and metric selection.
- Local Streamlit server started on 127.0.0.1:8501. Browser rendering and 55°C injection/detection were checked; red chart marker and dynamic explanation appeared. The actual anomaly-history CSV download event completed.
- Corrections made after execution: first-row history counts, integer-sensor injection dtype, partial-hour current context, replay-step state, bounded display bands and header spacing.

### Actual live API checks

| City | API timestamp UTC | Context rows | Decision |
|---|---|---:|---|
| Agartala | 2026-12-10 05:00:00+00:00 | 102 | NORMAL |
| Mumbai | 2026-12-10 05:00:00+00:00 | 102 | NORMAL |
| New Delhi | 2026-12-10 05:00:00+00:00 | 102 | NORMAL |

Initial live DNS failure was retried successfully. Detailed request/retrieval metadata and model scores are in reports/live_verification.json.

### Mandatory demonstration outputs

| Scenario | Measured decision |
|---|---|
| Normal weather | NORMAL |
| Temperature spike | PROBABLE SENSOR FAULT |
| Frozen humidity | PROBABLE SENSOR FAULT |
| Pressure drift | UNCERTAIN |
| Missing reading | PROBABLE SENSOR FAULT |
| Invalid humidity | PROBABLE SENSOR FAULT |
| Naturally unusual weather | METEOROLOGICALLY CONSISTENT EXTREME |
| Uncertain: limited history | UNCERTAIN |
| 55°C temperature example | PROBABLE SENSOR FAULT |

## Run

```bash
git clone https://github.com/Pragatisolver/SkyGuard-AI.git
cd SkyGuard-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Fresh setup/rebuild: install requirements; run python download_data.py, python train_model.py and python scenarios.py once. Full instructions and troubleshooting are in README.md.

## Remaining limitations

- Injected-fault results do not validate actual AWS failures. Drift recall is 33.71%; the gradual-pressure-drift demo remains UNCERTAIN. Mild spikes and biases can be missed.
- Three-variable/nearest-analogue context does not confirm extreme weather. Unmodified unusual reanalysis was checked separately, without independent labelled event validation.
- Live estimates differ from reanalysis; current-mode field accuracy is unknown. Unknown coordinates require local references. Raw scores are not calibrated probabilities.
- Only a binary classifier is trained; no LSTM, multiclass model, SHAP dashboard, hardware pilot or predictive maintenance. Anomaly history is the current loaded window.
- The Nexora presentation PDF was reviewed; a separate official problem-statement attachment was not available. The supplied brief and its requested 55°C example were implemented.

Next phase: acquire authorized physical AWS data and confirmed faults, evaluate across seasons/sites, improve drift/bias detection and independent station corroboration, calibrate scores, then consider an LSTM module and controlled hardware pilot.
