# SkyGuard AI

**[Open the live dashboard](https://skyguard-ai-pragatisolver.streamlit.app/)** · [Source code](https://github.com/Pragatisolver/SkyGuard-AI)

**Team Nexora · Smart India Hackathon 2026 · SIH26073 · Disaster Management**

A working Python/Streamlit prototype for probable temperature, surface-pressure and relative-humidity sensor/data anomalies. XGBoost uses authentic historical meteorology with separately simulated sensor faults. A conservative context policy distinguishes likely faults, unusual but historically supported weather, and cases requiring review.

This is a research demonstration, not an operational warning system. It does not confirm extreme weather events or establish accuracy on physical AWS failures.

## Try the live app

The dashboard is hosted on Streamlit Community Cloud. If it has gone to sleep, click **Yes, get this app back up!** and allow it to restart.

- **Historical replay:** explore the included New Delhi, Agartala and Mumbai observations with no new data download.
- **Current weather:** retrieve Open-Meteo estimates with recent context and the actual observation timestamp.
- **Simulation mode:** select **55°C temperature example**, click **Inject Anomaly**, then **Run Detection**. Use **Reset Simulation** to restore the authentic observations.
- Open **Model performance** for measured held-out results or **Anomaly history** to download the current window as CSV.

Verified on **18 December 2026** in the hosted app: historical replay, 55°C injection and real XGBoost inference, reset, performance metrics, anomaly-history CSV download, and current-weather retrieval. The 55°C test returned **PROBABLE SENSOR FAULT** with an uncalibrated model score of **0.951**, using its abrupt change and historical context. Reset returned **NORMAL**. The cloud runs Debian Linux with Python **3.14.11**; the full 33-test automated suite was run locally with Python **3.11.9**.

## Run the delivered prototype

The downloaded data and trained artifacts are included. Clone the repository, install the dependencies below once, then launch the dashboard:

```bash
git clone https://github.com/Pragatisolver/SkyGuard-AI.git
cd SkyGuard-AI
```

Historical replay and historical simulation work without internet after setup. Training does not run when Streamlit launches.

## Install on a fresh computer

Tested on **macOS 15.5, Apple Silicon arm64, Python 3.11.9**, using CPU XGBoost 3.2.0. Use Python 3.11 or 3.12; pinned dependencies are in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py
```

Open http://localhost:8501. For subsequent runs, activate `.venv` and run `python -m streamlit run app.py`. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`.

On macOS, XGBoost needs OpenMP. If import fails with `Library not loaded: @rpath/libomp.dylib`:

```bash
brew install libomp
python -c "import xgboost; print(xgboost.__version__)"
```

This missing runtime was encountered, installed, and verified on the actual Mac. The task environment reuses already installed Python packages through its project virtual environment; the fresh-install instructions above create an isolated environment. No CUDA, TensorFlow, Docker, database, React or FastAPI is required. The hosted Linux app passed the browser checks listed above; Windows has not been tested.

Only when data or model artifacts are absent, or when intentionally rebuilding:

```bash
python download_data.py
python train_model.py
python scenarios.py
python -m pytest -q
python -m streamlit run app.py
```

The default downloader includes all three demonstration cities for 2023–2025. It verifies year-cache checksums before reuse. To deliberately build a smaller Delhi-only dataset:

```bash
python download_data.py --cities "New Delhi"
python train_model.py
python scenarios.py
```

Rebuild the model after changing the dataset or feature pipeline. The shipped dataset-quality test expects the delivered three-city dataset. `--force` explicitly replaces year caches; it is not needed for ordinary startup. Restart Streamlit after rebuilding artifacts to clear its in-memory cache.

## Deploy with Streamlit Community Cloud

The repository includes the trained model, historical data and measured reports, so deployment does not require downloading data or retraining.

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app → Deploy from repo** (a public app from GitHub).
2. Use these settings:

   | Setting | Value |
   |---|---|
   | Repository | `Pragatisolver/SkyGuard-AI` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | Advanced settings → Python version | `3.14` (the verified hosted runtime) |
   | App URL | `skyguard-ai-pragatisolver` (use a different available name for a separate deployment) |
   | Secrets | None required |

3. Click **Deploy**, wait for the build to finish, and open the app URL provided by Streamlit.

`requirements.txt` selects the CPU-only XGBoost 3.2.0 package on Linux and the regular package on macOS/Windows. `packages.txt` installs the Linux OpenMP runtime (`libgomp1`). The app loads its saved artifacts on startup. The [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) explains the hosting settings.

Push application changes to `main` to update the hosted app. After replacing data or model artifacts, reboot the app from its Streamlit management panel to clear cached resources. Cloud-local current-weather caches and simulation state are temporary; download any anomaly history you want to keep. The included historical dataset remains available from GitHub after a restart.

If a build fails, inspect **Manage app → Logs**, check the Python version and dependency installation, and confirm that `data/` and `models/` are present. Historical replay and historical simulation can run without a fresh weather API request; Current weather needs network access.

## Authentic data and provenance

| Location | Requested latitude, longitude | 2023 | 2024 | 2025 | Total |
|---|---|---:|---:|---:|---:|
| New Delhi | 28.6139, 77.2090 | 8,760 | 8,784 | 8,760 | 26,304 |
| Agartala | 23.8315, 91.2868 | 8,760 | 8,784 | 8,760 | 26,304 |
| Mumbai | 19.0760, 72.8777 | 8,760 | 8,784 | 8,760 | 26,304 |
| **Total** | | **26,280** | **26,352** | **26,280** | **78,912** |

The downloaded range is **2023-01-01 00:00 through 2025-12-31 23:00 UTC**, inclusive. All requested hours are present: zero missing parameter values, zero duplicate location/timestamp rows, zero invalid readings under the configured broad screens, and zero hourly gaps. Leap day is included.

Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), explicitly requesting **ERA5** rather than a changing best-match blend. Open-Meteo historical reanalysis is **model-based meteorological data, not raw IMD/AWS sensor measurements**. Grid-cell coordinates can differ from the requested city point; both are recorded. Surface pressure is requested, not mean sea-level pressure.

| API variable | CSV/model column | Unit |
|---|---|---|
| `temperature_2m` | `temperature` | °C |
| `surface_pressure` | `pressure` | hPa |
| `relative_humidity_2m` | `humidity` | % |
| `time` | `timestamp` | UTC ISO timestamp |

`data/historical_weather.csv` is the unchanged combined source data. Its adjacent `.metadata.json` contains the exact request URLs, requested and returned coordinates, elevation, date ranges, retrieval times, units, quality reports and SHA-256 checksums. Nine separate city/year CSV caches and provenance files make partial failures recoverable. No historical observations were fabricated.

[NOAA GHCNh](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) contains physical station observations. NOAA was checked first: its official page reported migration-related access disruptions, its station-list link was unavailable to the lookup tool, and its bulk entry point exposed a dynamic object-store browser. To avoid an unreliable station-selection/variable-coverage pipeline in Phase 1, this implementation uses the explicitly permitted Open-Meteo fallback. It does not claim to have trained on NOAA observations.

Attribution: Open-Meteo and Copernicus/ECMWF ERA5. Review the provider's current [terms and data attribution](https://open-meteo.com/en/terms) before redistribution or commercial use.

The supplied six-page project presentation was read before implementation. It describes an XGBoost proof of concept followed by later LSTM work. The implementation follows the project brief, including its requested 55°C example. The presentation itself is not included in this repository.

## Data split and leakage prevention

The original timestamps are split globally across cities **before** any anomaly injection:

| Partition | Original rows | UTC start | UTC end |
|---|---:|---|---|
| Train, 70% | 55,236 | 2023-01-01 00:00 | 2025-02-06 03:00 |
| Validation, 15% | 11,838 | 2025-02-06 04:00 | 2025-07-20 13:00 |
| Test, 15% | 11,838 | 2025-07-20 14:00 | 2025-12-31 23:00 |

Each partition contains an unchanged series and an independently corrupted copy, featurized separately. Copies never cross partitions. Thus training uses 110,472 rows and evaluation uses 23,676 test rows, with 1,817 actually modified positive rows. The doubled rows are **not additional authentic observations**.

Every rolling feature uses `[t-24 hours, t)` or an explicitly earlier timestamp. There is no backward filling, future interpolation, centered window, original-value input or label input. Partition warmup has naturally missing features; native XGBoost missing-value handling is used. Current records never use later forecast timestamps. Dashboard replay is restricted to the held-out period so the fitted model and validation threshold precede the replay time.

## Feature engineering and models

The same `make_features()` function produces **62 features** for training and inference:

- For each sensor: current and previous reading, difference, hourly rate, past 24-hour mean/std/median/MAD, baseline deviation, standardized deviation, consecutive-identical count, missing/invalid indicators, valid-history count, past 24-hour lag and change, and short-vs-long historical trend.
- Hour and month, cyclic hour/month encodings, elapsed time and a gap indicator.
- Past-only rolling correlations for temperature–humidity, temperature–pressure and pressure–humidity. No fixed correlation sign is assumed.

Time is stored/displayed in UTC. Hour/month features use Asia/Kolkata for these Indian demonstration locations. Arbitrary coordinates are accepted for live retrieval, but unknown locations have no local profile and therefore return UNCERTAIN unless explicit QC evidence establishes a data fault.

The primary model is binary `XGBClassifier`: 150 estimators, depth 5, learning rate 0.05, row/column subsampling 0.8, random seed 42, CPU histogram trees, four threads. The threshold **0.35** maximizes validation F1 over 33 candidates from 0.10 to 0.90; ties prefer the higher threshold. Hyperparameters were not tuned on the test set. Scores are **uncalibrated model scores**, not confidence probabilities.

Global XGBoost gain importance is displayed. Local explanations derive from actual QC flags, changes, persistence, historical bands and model scores. They do not claim causal attribution or advanced SHAP analysis. Fault-type names are evidence-based hypotheses; only the normal/fault classifier is trained. Drift and bias are deliberately unresolved when evidence cannot separate them.

## Controlled sensor faults

`anomaly_injection.py` changes copies only. It supports spikes, frozen values, gradual drift, missing readings, invalid values and persistent bias, with configurable seeds, duration and magnitude. Training/validation/test seeds are 42/43/44. Faults are separated by clean intervals and include random signs and subtle/obvious magnitudes.

The audit records original value, modified value, sensor, fault type, timestamp, location, event ID and actual-change ground truth. A stuck value that happens to equal the original reading is not falsely labelled as a modified observation. The first 48 records per location remain clean for injection warmup. Audit CSVs are saved under `reports/`; they are never supplied as model inputs.

Simulator magnitude is an offset for spikes/bias, the terminal offset for drift, and an added amount beyond the invalid-value preset for invalid readings. It is unused for stuck/missing faults. Duration counts readings, usually hourly. Simulation presets explicitly disclose when they override custom controls.

## Context decision policy

All local profiles are learned only from clean training data. A robustly scaled nearest-neighbour reference uses the three values, their rates, hour and month encodings. Up to 6,000 training rows per city form the reference. The support radius is 1.5 times the training 99.5th-percentile non-self neighbour distance. This is a transparent heuristic support test, not a meteorological proof.

Each city's 1–99% value range, 99.5th-percentile absolute rates and 99.9th-percentile persistence counts are learned. Minimum rate/persistence floors avoid unstable thresholds in very quiet/quantized series.

Decision priority:

1. Missing/non-finite/physically invalid readings → **PROBABLE SENSOR FAULT**, even without enough ML history. Temperature −90…65°C, pressure 300…1100 hPa and humidity 0…100% are broad deployment screens, not learned weather-extreme definitions. Temperature **55°C is not automatically invalid**.
2. Fewer than 12 valid past readings per sensor, a temporal gap, or an unknown local profile → **UNCERTAIN**. Missing timestamps are reported through continuity checks; rows are not silently invented.
3. Model score ≥ validation threshold plus either unusually strong rate/persistence evidence or a very distant joint-weather analogue → **PROBABLE SENSOR FAULT**.
4. Conflicting high model/temporal evidence, or unusual weather lacking local support → **UNCERTAIN**.
5. Unusual value or recent-baseline deviation with a supported local analogue, low model score and no strong fault evidence → **METEOROLOGICALLY CONSISTENT EXTREME**. This means unusual and plausible under this limited reference, **not a confirmed event**.
6. Otherwise → **NORMAL**.

The recent expected band is a descriptive past mean ± max(3 std, a sensor-specific floor), bounded by the physical screen. It is not a forecast confidence interval. Raw readings are never clipped or replaced. Repeated faults can contaminate rolling baselines, a known weakness.

Health uses the last 24 analyzed observations per sensor: fault frequency ≥20% or at least three consecutive faults means “Fault suspected”; any lesser fault/review evidence means “Monitor”; otherwise “Healthy”. It is not a maintenance prediction.

## Measured results

These are actual saved held-out measurements, reproduced by `train_model.py`:

| System | Accuracy | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| XGBoost + QC | 97.01% | 91.22% | 67.47% | 77.57% | 0.540% |
| Traditional thresholds | 94.86% | 90.44% | 36.98% | 52.50% | 0.325% |
| Final context policy | 95.56% | 99.74% | 42.27% | 59.37% | 0.009% |

Raw XGBoost has the same metrics as XGBoost+QC in this particular test: the model already detected the missing/invalid examples. QC is still independently enforced at inference.

The context policy abstains on **3.18%** of test rows. Its binary metrics count only PROBABLE SENSOR FAULT as positive; UNCERTAIN counts negative. Its high precision comes with substantial missed-fault risk; it is not simply “better accuracy”. Review abstentions separately.

XGBoost confusion matrix, rows actual [normal,fault], columns predicted [normal,fault]: `[[21741,118],[591,1226]]`. Threshold baseline: `[[21788,71],[1145,672]]`. Context policy: `[[21857,2],[1049,768]]`.

Per injected fault recall: spike 48.15% (27 rows), stuck 69.03% (381), drift 33.71% (445), missing 100% (98), invalid 100% (441), bias 61.41% (425). These are row-level measurements, not independent event counts or field accuracy guarantees.

There were 366 unmodified test reanalysis rows outside the local training 1–99% ranges: 365 received the plausible-extreme decision and one UNCERTAIN. This is a separate statistical tail check, not verification of real-world severe-weather events. No labelled reference events were available.

## Dashboard demonstration

Choose **Historical replay**, **Current weather**, or **Simulation mode** in the sidebar. Replay has a UTC date/hour selector. Simulation can use historical records or current estimates.

Choose a preset, click **Inject Anomaly**, then **Run Detection**. Injection clears stale predictions; detection runs genuine saved-model inference. **Reset Simulation** restores the authentic base window. The audit is displayed separately from predictions. Charts show the last 72 readings and red fault markers; missing-value markers sit at the baseline and are labelled as such. The current window's anomaly history can be downloaded as CSV.

`python scenarios.py` runs all mandatory scenarios and saves actual outputs in `reports/demo_results.json`:

| Scenario | Measured decision in the saved demo |
|---|---|
| Authentic normal weather | NORMAL |
| Temperature spike | PROBABLE SENSOR FAULT |
| Frozen humidity | PROBABLE SENSOR FAULT |
| Gradual pressure drift | UNCERTAIN |
| Missing temperature | PROBABLE SENSOR FAULT |
| Humidity above 100% | PROBABLE SENSOR FAULT |
| Unmodified statistically unusual weather | METEOROLOGICALLY CONSISTENT EXTREME |
| Authentic reading with insufficient history | UNCERTAIN |
| Temperature set to 55°C in authentic context | PROBABLE SENSOR FAULT |

The 55°C explanation depends on the sharp rise and learned context. The same value with only one row returns UNCERTAIN. The pressure drift is not reliably resolved by this first model; the UI/report preserves that result. Choosing another date, magnitude or location can legitimately change any model decision.

## Current weather and network failures

[Open-Meteo Forecast API](https://open-meteo.com/en/docs) supplies model-derived current estimates and four days of hourly context. Future timestamps are excluded; current data at an exact hourly timestamp replaces that hour, while subhourly current records follow earlier hourly context. Rates account for elapsed time. The dashboard shows the source, actual observation timestamp and retrieval timestamp.

```bash
python download_data.py --current "New Delhi"
```

Live retrieval and saved-model inference were executed successfully for New Delhi, Agartala and Mumbai; `reports/live_verification.json` records the actual results. One early DNS failure was retried successfully. Internet errors use only a checksum-verified previous current cache and display a prominent STALE CACHE warning. With no verified cache, the UI explains the failure and directs you to offline replay. No invented weather is substituted. Requests have bounded timeouts and limited retries; the Streamlit request cache lasts ten minutes.

## Tests and files

```bash
python -m pytest -q --junitxml=reports/pytest_results.xml
python -m pip check
```

33 automated tests passed after fixing first-row history counts and injection numeric dtypes. Checks cover data quality, split disjointness, causality/prefix invariance, location boundaries, all fault types and audits, reproducibility, duplicate/unit rejection, gaps, missing/invalid/infinite values, 55°C context, unknown locations, artifact reloads, metrics recomputation, API outage/cache integrity, future exclusion, health, offline inference, and Streamlit simulation/current-weather controls including manual coordinates and refresh. Browser checks also exercised 55°C injection/detection, chart rendering and actual CSV download.

| File | Purpose |
|---|---|
| `app.py` | Streamlit monitoring, simulation, metrics and CSV history |
| `config.py` | Units, cities, model starting configuration and paths |
| `download_data.py` | Authentic historical/live downloads and verified caches |
| `preprocessing.py` | Validation, chronological split and causal features |
| `anomaly_injection.py` | Auditable faults on copies |
| `train_model.py` | CPU training, validation threshold and held-out reporting |
| `predict.py` | Checked artifact loading and shared inference |
| `context_engine.py` | Learned local profiles, decisions, explanations, health and baseline |
| `scenarios.py` | Repeatable demo cases and measured outcomes |
| `models/` | XGBoost JSON, feature/config metadata and trusted local context Joblib |
| `reports/` | Metrics, test predictions, injection audits, demos, live verification and test XML |
| `tests/test_pipeline.py` | Automated pipeline and dashboard tests |

## Troubleshooting and limitations

- **Missing library / XGBoost import failure:** activate the intended environment, install requirements, install `libomp` on macOS, and use native arm64 Python on Apple Silicon. Run `python -m pip check`.
- **Port 8501 in use:** stop the existing Streamlit process or run `python -m streamlit run app.py --server.port 8502`.
- **Download/API failure:** retain verified caches, retry with internet access, or select historical replay. Never replace failed downloads with synthetic weather.
- **Checksum/schema mismatch:** investigate changed files, then explicitly re-download/retrain. Model/context files are a matched pair. Joblib files must come from a trusted source.
- **Changes not visible:** restart Streamlit after replacing data/model artifacts. Reset simulation after changing a scenario.
- **Subtle drift/bias and mild spikes:** many remain undetected or uncertain. Longer persistence can also make baselines adapt to corruption.
- **Distribution and evaluation limits:** reanalysis is smoother than real sensors; no actual labelled AWS faults were used. Synthetic positives and repeated clean/corrupted rows are correlated, accuracy is class-imbalanced, and this single chronological test period emphasizes July–December. There is no calibration, independent event validation or uncertainty interval on the measured metrics.
- **Context limits:** nearest historical analogues and three variables are insufficient to confirm or exclude real meteorological extremes. Current forecast estimates differ from ERA5 training data; their accuracy is not established by the historical test metrics. Custom locations lack local profiles.
- **Scope:** no multiclass fault model, LSTM, advanced SHAP, hardware integration, predictive maintenance or persistent incident database. History is the current loaded window, not a cross-session incident log.

## Next phase

Obtain authorized physical AWS observations and technician-confirmed fault labels; add independent nearby-station checks and credible extreme-event references. Evaluate sensitivity by magnitude/duration and season, reduce drift/bias misses using longer causal context, calibrate scores on separate data, and test region/time transfer. Then consider LSTM through the existing feature/prediction boundary, local SHAP explanations and a controlled hardware pilot. Keep operator review until field evidence supports stronger automation.
