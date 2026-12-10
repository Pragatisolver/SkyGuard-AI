"""One causal feature pipeline shared by offline training and live inference."""
import numpy as np
import pandas as pd
from config import SENSORS, BOUNDS, UNITS


def prepare(frame, units=None):
    """Sort a copy; never fill, clip or overwrite raw readings. Reject ambiguous time."""
    required = {"timestamp", "location", *SENSORS}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Required columns missing: {sorted(missing)}")
    if units is not None and units != UNITS:
        raise ValueError(f"Expected units {UNITS}, received {units}")
    out = frame.copy(deep=True)
    out["timestamp"] = pd.to_datetime(out.timestamp, utc=True, errors="raise")
    if out.timestamp.isna().any() or out.location.isna().any():
        raise ValueError("Missing timestamp/location: retain and investigate the source file.")
    if out.duplicated(["location", "timestamp"]).any():
        raise ValueError("Duplicate location/timestamp rows; resolve explicitly in the source.")
    for sensor in SENSORS:
        out[sensor] = pd.to_numeric(out[sensor], errors="raise")
    return out.sort_values(["location", "timestamp"]).reset_index(drop=True)


def quality_report(frame):
    out = prepare(frame)
    return {"records": len(out), "duplicate_timestamps": 0,
            "missing": {s: int(out[s].isna().sum()) for s in SENSORS},
            "invalid": {s: int((out[s].notna() & ~out[s].between(*BOUNDS[s])).sum()) for s in SENSORS},
            "non_hourly_intervals": int(out.groupby("location").timestamp.diff().dropna().ne(pd.Timedelta(hours=1)).sum()),
            "units": UNITS,
            "ranges": {s: [float(out[s].min()), float(out[s].max())] for s in SENSORS}}


def split_chronologically(frame):
    """Split global timestamps before injection; even different cities cannot cross time cuts."""
    frame = prepare(frame)
    times = np.sort(frame.timestamp.unique())
    if len(times) < 200:
        raise ValueError("At least 200 distinct hourly timestamps required for training.")
    a, b = times[int(len(times) * .70)], times[int(len(times) * .85)]
    return {"train": frame[frame.timestamp < a].reset_index(drop=True),
            "validation": frame[(frame.timestamp >= a) & (frame.timestamp < b)].reset_index(drop=True),
            "test": frame[frame.timestamp >= b].reset_index(drop=True)}


def _mad(values):
    return np.nanmedian(np.abs(values - np.nanmedian(values)))


def _features_one(g):
    t = pd.DatetimeIndex(g.timestamp)
    # The rolling interval is [t-24h, t), explicitly excluding the current reading.
    x = g[list(SENSORS)].copy().set_axis(t)
    f = pd.DataFrame(index=t)
    elapsed = t.to_series().diff().dt.total_seconds() / 3600
    consecutive = elapsed.between(.01, 1.5)
    f["elapsed_hours"] = elapsed
    f["gap"] = (~consecutive).astype(int)
    local = t.tz_convert("Asia/Kolkata")
    f["hour"] = local.hour + local.minute / 60
    f["month"] = local.month
    f["hour_sin"] = np.sin(2 * np.pi * f.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * f.hour / 24)
    f["month_sin"] = np.sin(2 * np.pi * (f.month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (f.month - 1) / 12)
    for s in SENSORS:
        raw = x[s]
        # Non-finite readings remain in raw output; NaN is safe native missing input to XGBoost.
        v = raw.replace([np.inf, -np.inf], np.nan)
        prev = v.shift(1).where(consecutive)
        r = v.rolling("24h", min_periods=6, closed="left")
        f[s] = v
        f[s + "_previous"] = prev
        f[s + "_diff"] = v - prev
        f[s + "_rate"] = (v - prev) / elapsed.where(elapsed > 0)
        f[s + "_mean"] = r.mean()
        f[s + "_std"] = r.std()
        f[s + "_median"] = r.median()
        f[s + "_mad"] = r.apply(_mad, raw=True)
        f[s + "_deviation"] = v - f[s + "_mean"]
        f[s + "_z"] = f[s + "_deviation"] / f[s + "_std"].clip(lower={"temperature": .5, "pressure": .3, "humidity": 2}[s])
        equal = v.eq(v.shift()) & v.notna() & consecutive
        f[s + "_identical"] = equal.groupby((~equal).cumsum()).cumcount() + 1
        f[s + "_missing"] = raw.isna().astype(int)
        f[s + "_invalid"] = (raw.notna() & ~raw.between(*BOUNDS[s])).astype(int)
        f[s + "_history_count"] = v.rolling("24h", closed="left", min_periods=0).count()
        lag = v.reindex(t - pd.Timedelta(hours=24), method="pad", tolerance=pd.Timedelta(hours=1))
        f[s + "_lag24"] = lag.to_numpy()
        f[s + "_daily_deviation"] = v.to_numpy() - lag.to_numpy()
        f[s + "_trend"] = v.rolling("6h", closed="left", min_periods=3).mean() - r.mean()
    for a, b in [("temperature", "humidity"), ("temperature", "pressure"), ("pressure", "humidity")]:
        # Correlations are empirical; no fixed sign is assumed.
        f[a + "_" + b + "_corr"] = x[a].rolling("24h", closed="left", min_periods=8).corr(x[b])
    return f.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def make_features(frame):
    frame = prepare(frame)
    return pd.concat([_features_one(g) for _, g in frame.groupby("location", sort=True)], ignore_index=True)


def quality_mask(features):
    return features[[s + suffix for s in SENSORS for suffix in ("_missing", "_invalid")]].max(axis=1).gt(0).to_numpy()
