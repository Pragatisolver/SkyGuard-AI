"""Controlled faults on copies of authentic data. Audit labels never enter features."""
import numpy as np
import pandas as pd
from config import SENSORS, FAULTS
from preprocessing import prepare

LOG_COLUMNS = ["timestamp", "location", "sensor", "fault_type", "original_reading", "modified_reading", "label", "event_id"]


def inject_fault(frame, sensor, fault_type, start, duration=1, magnitude=10., event_id="manual"):
    out = prepare(frame)
    if sensor not in SENSORS or fault_type not in FAULTS:
        raise ValueError("Unknown sensor or fault type")
    if not 0 <= start < len(out) or duration < 1:
        raise ValueError("Invalid injection start/duration")
    indices = list(range(start, min(start + duration, len(out))))
    if out.loc[indices, "location"].nunique() != 1:
        raise ValueError("An event cannot cross location boundaries")
    original = out.loc[indices, sensor].to_numpy(dtype=float).copy()
    out[sensor] = out[sensor].astype(float)
    if fault_type in ("spike", "bias"):
        modified = original + magnitude
    elif fault_type == "drift":
        modified = original + np.linspace(magnitude / len(indices), magnitude, len(indices))
    elif fault_type == "stuck":
        prior = start - 1 if start and out.loc[start-1, "location"] == out.loc[start, "location"] else start
        modified = np.full(len(indices), out.loc[prior, sensor])
    elif fault_type == "missing":
        modified = np.full(len(indices), np.nan)
    else:
        invalid = {"temperature": 80., "pressure": -10., "humidity": 110.}[sensor]
        modified = np.full(len(indices), invalid + abs(magnitude))
    out.loc[indices, sensor] = modified
    changed = ~np.isclose(original, modified, equal_nan=True)
    log = pd.DataFrame({"timestamp": out.loc[indices, "timestamp"].to_numpy(),
                        "location": out.loc[indices, "location"].to_numpy(), "sensor": sensor,
                        "fault_type": fault_type, "original_reading": original,
                        "modified_reading": modified, "label": changed.astype(int), "event_id": event_id})
    return out, log


def inject_partition(frame, seed=42, spacing=72, magnitude_scale=1.0):
    """Disjoint events, random signs and subtle/obvious magnitudes; enough causal warmup."""
    out = prepare(frame)
    rng = np.random.default_rng(seed)
    logs = []
    for city, group in out.groupby("location", sort=True):
        offset = group.index[0]
        for event, position in enumerate(range(48, len(group) - 32, spacing)):
            start = int(offset + position + rng.integers(0, 12))
            kind = FAULTS[event % len(FAULTS)]
            sensor = str(rng.choice(SENSORS))
            duration = 1 if kind == "spike" else int(rng.integers(8, 25))
            if kind == "missing":
                duration = int(rng.integers(1, 7))
            limits = {"temperature": (1.5, 18.), "pressure": (1., 22.), "humidity": (4., 40.)}
            magnitude = rng.uniform(*limits[sensor]) * rng.choice([-1, 1]) * magnitude_scale
            out, log = inject_fault(out, sensor, kind, start, duration, magnitude, f"{seed}-{city}-{event}")
            logs.append(log)
    return out, pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(columns=LOG_COLUMNS)


def labels_for(frame, log):
    out = prepare(frame)
    if log.empty:
        return np.zeros(len(out), dtype=int), np.full(len(out), "normal", dtype=object)
    changed = log[log.label == 1].groupby(["location", "timestamp"], as_index=False).agg(label=("label", "max"), fault_type=("fault_type", "first"))
    merged = out[["location", "timestamp"]].merge(changed, how="left", on=["location", "timestamp"], validate="one_to_one")
    return merged.label.fillna(0).to_numpy(dtype=int), merged.fault_type.fillna("normal").to_numpy()
