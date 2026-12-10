"""Small shared contract for the Phase 1 CPU prototype."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SENSORS = ("temperature", "pressure", "humidity")
UNITS = {"temperature": "°C", "pressure": "hPa", "humidity": "%"}
VARIABLES = {"temperature_2m": "temperature", "surface_pressure": "pressure",
             "relative_humidity_2m": "humidity"}
CITIES = {"New Delhi": (28.6139, 77.2090), "Agartala": (23.8315, 91.2868),
          "Mumbai": (19.0760, 72.8777)}
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOURCE = "Open-Meteo / ERA5 historical reanalysis (model-based; not raw AWS measurements)"
CURRENT_SOURCE = "Open-Meteo Forecast API (model-derived estimates; not physical AWS measurements)"
FAULTS = ("spike", "stuck", "drift", "missing", "invalid", "bias")
# Broad plausibility screens, not climatological extreme-weather cutoffs.
# 55 °C is deliberately inside the temperature screen.
BOUNDS = {"temperature": (-90, 65), "pressure": (300, 1100), "humidity": (0, 100)}
MODEL_CONFIG = dict(n_estimators=150, max_depth=5, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, random_state=42,
                    tree_method="hist", device="cpu", n_jobs=4,
                    objective="binary:logistic", eval_metric="logloss")
