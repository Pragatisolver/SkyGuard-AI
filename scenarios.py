"""Small repeatable demo fixtures; predictions always come from the saved model."""
import json
import pandas as pd
from config import REPORTS
from download_data import load_verified
from anomaly_injection import inject_fault
from predict import predict, load_artifacts
from preprocessing import split_chronologically
from context_engine import NORMAL, EXTREME

SCENARIOS = ["Custom fault", "Normal weather", "Temperature spike", "Frozen humidity", "Pressure drift",
             "Missing reading", "Invalid humidity", "Naturally unusual weather", "Uncertain: limited history", "55°C temperature example"]
PRESETS = {"Temperature spike": ("temperature", "spike", 18., 1),
           "Frozen humidity": ("humidity", "stuck", 0., 36),
           "Pressure drift": ("pressure", "drift", 22., 24),
           "Missing reading": ("temperature", "missing", 0., 1),
           "Invalid humidity": ("humidity", "invalid", 5., 1)}


def apply_scenario(base, scenario, sensor="temperature", fault="spike", magnitude=18., duration=1):
    if scenario in ("Normal weather", "Naturally unusual weather"):
        return base.copy(), pd.DataFrame()
    if scenario == "Uncertain: limited history":
        return base.tail(1).reset_index(drop=True), pd.DataFrame()
    if scenario in PRESETS:
        sensor, fault, magnitude, duration = PRESETS[scenario]
    if scenario == "55°C temperature example":
        sensor, fault, magnitude, duration = "temperature", "spike", 55. - base.iloc[-1].temperature, 1
    return inject_fault(base, sensor, fault, max(0, len(base) - duration), duration, magnitude)


def run_demos():
    full, _ = load_verified()
    test = split_chronologically(full)["test"]
    artifacts = load_artifacts()
    # Select authentic examples by actual measured inference; do not fabricate weather.
    authentic = pd.read_csv(REPORTS / "test_predictions.csv")
    authentic = authentic[(authentic.series == "authentic") & (authentic.location == "New Delhi")]
    examples = {}
    for label, status in [("normal", NORMAL), ("unusual", EXTREME)]:
        matches = authentic[authentic.decision == status]
        if len(matches):
            examples[label] = matches.iloc[len(matches)//2].timestamp
    city = test[test.location == "New Delhi"].reset_index(drop=True)
    rows = []
    for name in SCENARIOS[1:]:
        end = examples.get("unusual" if name == "Naturally unusual weather" else "normal", str(city.timestamp.iloc[-1]))
        base = city[city.timestamp <= pd.Timestamp(end)].tail(192).reset_index(drop=True)
        modified, audit = apply_scenario(base, name)
        result, _ = predict(modified, artifacts)
        latest = result.iloc[-1]
        rows.append(dict(scenario=name, timestamp=str(latest.timestamp), decision=latest.decision,
                         model_score=float(latest.model_score), affected_sensor=latest.affected_sensor,
                         probable_fault_type=latest.probable_fault_type, reason=latest.reason,
                         modified_readings=len(audit), authentic_base_rows=len(base)))
    report = {"examples": examples, "scenarios": rows,
              "note": "These are observed model outputs, not hardcoded expected labels. 55°C is a simulated test on authentic context; limited-history case uses a real unmodified row."}
    (REPORTS / "demo_results.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(rows)[["scenario", "decision", "model_score"]].to_string(index=False))
    return report


if __name__ == "__main__":
    run_demos()
