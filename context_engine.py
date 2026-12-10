"""Conservative, auditable context policy; it does not confirm weather events."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from config import SENSORS, UNITS, BOUNDS

NORMAL = "NORMAL"
FAULT = "PROBABLE SENSOR FAULT"
EXTREME = "METEOROLOGICALLY CONSISTENT EXTREME"
UNCERTAIN = "UNCERTAIN"
CONTEXT_COLUMNS = [*SENSORS, *[s + "_rate" for s in SENSORS], "hour_sin", "hour_cos", "month_sin", "month_cos"]


def fit_context(clean, features):
    """Fit local joint value/change/season analogues on clean TRAINING records only."""
    profiles = {}
    for city, group in clean.groupby("location", sort=True):
        f = features.loc[group.index]
        valid = f[CONTEXT_COLUMNS].dropna()
        reference = valid.sample(n=min(6000, len(valid)), random_state=42).sort_index()
        scaler = RobustScaler().fit(reference)
        z = scaler.transform(reference)
        neighbors = NearestNeighbors(n_neighbors=2, n_jobs=1).fit(z)
        distances = neighbors.kneighbors(z)[0][:, 1]  # Exclude the self-neighbour.
        profiles[city] = {"scaler": scaler, "neighbors": neighbors,
                          "distance_limit": float(np.quantile(distances, .995) * 1.5),
                          "reference_rows": len(reference), "training_rows": len(group),
                          "sensors": {s: {"low": float(group[s].quantile(.01)), "high": float(group[s].quantile(.99)),
                                          "rate_limit": float(max(f[s + "_rate"].abs().quantile(.995), {"temperature": 2., "pressure": 1., "humidity": 5.}[s])),
                                          "stuck_limit": int(max(12, f[s + "_identical"].quantile(.999) + 2))}
                                      for s in SENSORS}}
    return profiles


def threshold_detector(features):
    """Traditional fixed thresholds; same causal inputs and QC as the ML evaluation."""
    prediction = np.zeros(len(features), dtype=bool)
    for s in SENSORS:
        prediction |= features[s + "_missing"].eq(1).to_numpy() | features[s + "_invalid"].eq(1).to_numpy()
        prediction |= features[s + "_rate"].abs().gt({"temperature": 8, "pressure": 6, "humidity": 30}[s]).to_numpy()
        prediction |= features[s + "_identical"].ge(18).to_numpy()
    return prediction.astype(int)


def decide(frame, features, scores, profiles, threshold):
    results = []
    support, distance = np.zeros(len(frame), dtype=bool), np.full(len(frame), np.nan)
    for city, group in frame.groupby("location", sort=True):
        if city not in profiles:
            continue
        p = profiles[city]
        valid = features.loc[group.index, CONTEXT_COLUMNS].dropna()
        if len(valid):
            d = p["neighbors"].kneighbors(p["scaler"].transform(valid), n_neighbors=1)[0][:, 0]
            distance[valid.index] = d
            support[valid.index] = d <= p["distance_limit"]
    frows = features.to_dict("records")
    for i, row in frame.iterrows():
        f = frows[i]
        p = profiles.get(row.location)
        score = float(scores[i])
        qc, strong, unusual, evidence = [], [], [], []
        for s in SENSORS:
            v, mean, sd = row[s], f[s + "_mean"], f[s + "_std"]
            spread = max(sd * 3 if np.isfinite(sd) else np.nan, {"temperature": 1.5, "pressure": 1., "humidity": 6.}[s])
            e = dict(sensor=s, observed=float(v), expected_low=float(np.clip(mean - spread, *BOUNDS[s])), expected_high=float(np.clip(mean + spread, *BOUNDS[s])),
                     deviation=float(v - mean), rate=float(f[s + "_rate"]), identical=int(f[s + "_identical"]))
            if f[s + "_missing"]:
                qc.append(s); e.update(kind="missing", reason=f"{s.title()} has no observation; inspect telemetry and sensor power.")
            elif f[s + "_invalid"]:
                qc.append(s); e.update(kind="invalid", reason=f"{s.title()} reading {v:g} {UNITS[s]} is outside the configured physical plausibility screen.")
            elif p:
                limits = p["sensors"][s]
                is_stuck = f[s + "_identical"] >= limits["stuck_limit"]
                is_jump = abs(f[s + "_rate"]) > 1.5 * limits["rate_limit"]
                if is_stuck or is_jump:
                    strong.append(s)
                if v < limits["low"] or v > limits["high"] or abs(f[s + "_z"]) > 3:
                    unusual.append(s)
                if is_stuck:
                    e.update(kind="stuck (suspected)", reason=f"{s.title()} repeated for {e['identical']} consecutive readings, beyond its learned local persistence limit ({limits['stuck_limit']}).")
                elif is_jump:
                    e.update(kind="spike (suspected)", reason=f"{s.title()} changed {e['rate']:+.2f} {UNITS[s]}/hour, beyond 1.5× its learned usual change limit ({limits['rate_limit']:.2f}).")
                else:
                    e.update(kind="drift / bias (unresolved)", reason=f"{s.title()} differs from its past-only 24-hour mean by {e['deviation']:+.2f} {UNITS[s]}.")
            else:
                e.update(kind="unresolved", reason="No training reference exists for this location.")
            evidence.append(e)
        enough = all(f[s + "_history_count"] >= 12 for s in SENSORS) and not f["gap"]
        above = score >= threshold
        severe_mismatch = bool(p and np.isfinite(distance[i]) and distance[i] > 1.5 * p["distance_limit"])
        if qc:
            decision, affected, severity = FAULT, qc, "High"
            reason = "Explicit quality-control failure. " + " ".join(e["reason"] for e in evidence if e["sensor"] in qc)
            action = "Check telemetry, units and sensor power; retain the raw reading and flag it for review."
        elif not enough or p is None:
            decision, affected, severity = UNCERTAIN, list(SENSORS), "Review"
            reason = "Insufficient continuous past context or no location-specific training reference. The ML score alone cannot determine a fault."
            action = "Collect at least 12 recent valid hourly observations and obtain a local reference before deciding."
        elif above and (strong or severe_mismatch):
            affected = strong or sorted(SENSORS, key=lambda s: abs(f[s + "_z"]) if np.isfinite(f[s + "_z"]) else 0, reverse=True)[:1]
            decision, severity = FAULT, "High" if qc or strong else "Moderate"
            reason = "XGBoost score exceeds the validation-selected threshold. " + " ".join(e["reason"] for e in evidence if e["sensor"] in affected)
            reason += " Joint weather context has a historical analogue." if support[i] else " Joint values and changes lack a close learned historical analogue."
            action = "Inspect the indicated sensor and compare an independent nearby station before accepting or correcting data."
        elif above or strong or (unusual and not support[i]):
            decision, affected, severity = UNCERTAIN, strong or unusual or list(SENSORS), "Review"
            reason = "Model, temporal and learned weather-context evidence disagree or lack support. " + " ".join(e["reason"] for e in evidence if e["sensor"] in affected)
            action = "Review neighbouring stations and additional weather variables; do not automatically discard this reading."
        elif unusual and support[i]:
            decision, affected, severity = EXTREME, unusual, "Informational"
            reason = "Outside the learned local 1–99% range or recent baseline, but joint values, changes and season have a historical analogue; model score is below the fault threshold. This does not confirm an extreme weather event."
            action = "Retain the observation and seek independent meteorological corroboration."
        else:
            decision, affected, severity = NORMAL, [], "Low"
            reason = "No quality-control failure or strong temporal fault evidence; the model score is below the fault threshold."
            action = "Continue monitoring."
        chosen = [e for e in evidence if e["sensor"] in affected]
        results.append(dict(timestamp=row.timestamp, location=row.location, decision=decision,
                            affected_sensor=", ".join(affected) or "None", reading="; ".join(f"{e['sensor']}: {e['observed']:.2f} {UNITS[e['sensor']]}" for e in chosen),
                            probable_fault_type="; ".join(dict.fromkeys(e["kind"] for e in chosen)) if decision in (FAULT, UNCERTAIN) else "None",
                            model_score=score, severity=severity, reason=reason, recommended_action=action,
                            context_supported=bool(support[i]), context_distance=float(distance[i]), evidence=evidence))
    return pd.DataFrame(results)


def sensor_health(results, window=24):
    recent = results.tail(window)
    output = {}
    for s in SENSORS:
        affects = recent.affected_sensor.str.contains(s)
        fault = affects & recent.decision.eq(FAULT)
        review = affects & recent.decision.eq(UNCERTAIN)
        run = 0
        for value in reversed(fault.to_list()):
            if not value:
                break
            run += 1
        frequency = float(fault.mean()) if len(recent) else 0.
        output[s] = dict(status="Fault suspected" if frequency >= .2 or run >= 3 else "Monitor" if fault.any() or review.any() else "Healthy",
                         fault_frequency=frequency, consecutive_faults=run, observations=len(recent))
    return output
