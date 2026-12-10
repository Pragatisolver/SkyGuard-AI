"""Reproducible chronological training, validation-only threshold selection, held-out evaluation."""
import json
import platform
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from config import DATA, MODELS, REPORTS, MODEL_CONFIG, SENSORS, FAULTS
from download_data import load_verified, sha256
from preprocessing import split_chronologically, make_features, quality_mask
from anomaly_injection import inject_partition, labels_for
from context_engine import fit_context, threshold_detector, decide, FAULT, UNCERTAIN


def metrics(y, predicted, kinds):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, predicted)), precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)), f1=float(f1_score(y, predicted, zero_division=0)),
                false_positive_rate=float(fp / (fp + tn)) if fp + tn else 0.,
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]],
                records=len(y), positives=int(np.sum(y)),
                per_fault_type={kind: {"records": int(np.sum(kinds == kind)),
                                       "recall": float(np.mean(predicted[kinds == kind])) if np.any(kinds == kind) else None}
                                for kind in FAULTS})


def train():
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    original, source = load_verified()
    splits = split_chronologically(original)
    datasets = {}
    for i, (name, clean) in enumerate(splits.items()):
        print(f"Preparing {name}: {len(clean):,} original records", flush=True)
        corrupt, audit = inject_partition(clean, seed=42 + i)
        audit.to_csv(REPORTS / f"{name}_injection_audit.csv", index=False)
        clean_features, fault_features = make_features(clean), make_features(corrupt)
        y, kinds = labels_for(corrupt, audit)
        # Copies remain inside this partition and are featurized as separate time series.
        X = pd.concat([clean_features, fault_features], ignore_index=True)
        target = np.concatenate([np.zeros(len(clean), dtype=int), y])
        types = np.concatenate([np.full(len(clean), "normal", dtype=object), kinds])
        datasets[name] = dict(X=X, y=target, types=types, clean=clean, corrupt=corrupt,
                              clean_features=clean_features, fault_features=fault_features)
    tr, val, test = [datasets[k] for k in ("train", "validation", "test")]
    print("Training XGBoost on CPU…", flush=True)
    model = xgb.XGBClassifier(**MODEL_CONFIG)
    model.fit(tr["X"], tr["y"], eval_set=[(val["X"], val["y"])], verbose=False)
    vs = model.predict_proba(val["X"])[:, 1]
    candidates = np.linspace(.10, .90, 33)
    tuning = [{"threshold": float(t), "f1": float(f1_score(val["y"], (vs >= t) | quality_mask(val["X"]))) } for t in candidates]
    threshold = max(tuning, key=lambda r: (r["f1"], r["threshold"]))["threshold"]
    print(f"Selected threshold on validation only: {threshold:.3f}", flush=True)
    profiles = fit_context(tr["clean"], tr["clean_features"])
    scores = model.predict_proba(test["X"])[:, 1]
    report = {"evaluation": "Held-out chronological test: clean records plus independently injected copies; no field-failure labels.",
              "positive_class": "Injected, actually modified sensor reading", "confusion_matrix_axes": "rows: actual [normal, fault]; columns: predicted [normal, fault]",
              "xgboost": metrics(test["y"], (scores >= threshold).astype(int), test["types"]),
              "xgboost_with_qc": metrics(test["y"], ((scores >= threshold) | quality_mask(test["X"])).astype(int), test["types"]),
              "threshold_baseline": metrics(test["y"], threshold_detector(test["X"]), test["types"]),
              "validation_threshold_search": tuning, "threshold": threshold}
    print("Evaluating context decisions on held-out clean and injected series…", flush=True)
    n = len(test["clean"])
    clean_result = decide(test["clean"], test["clean_features"], scores[:n], profiles, threshold)
    fault_result = decide(test["corrupt"], test["fault_features"], scores[n:], profiles, threshold)
    all_result = pd.concat([clean_result, fault_result], ignore_index=True)
    report["context_policy"] = metrics(test["y"], all_result.decision.eq(FAULT).to_numpy(dtype=int), test["types"])
    report["context_policy"]["uncertain_rate"] = float(all_result.decision.eq(UNCERTAIN).mean())
    report["context_policy"]["scoring_note"] = "Only PROBABLE SENSOR FAULT counts positive. UNCERTAIN is an abstention, counted negative for these metrics; report abstention rate alongside recall."
    unusual = np.zeros(n, dtype=bool)
    for city, group in test["clean"].groupby("location"):
        for s in SENSORS:
            limits = profiles[city]["sensors"][s]
            unusual[group.index] |= ~group[s].between(limits["low"], limits["high"]).to_numpy()
    report["unmodified_unusual_weather"] = {"records": int(unusual.sum()),
        "selection": "Unmodified test reanalysis outside training location-specific 1–99% parameter quantiles.",
        "decision_counts": clean_result.loc[unusual, "decision"].value_counts().to_dict(),
        "limitation": "Statistically unusual reanalysis only; no independently verified extreme event labels. Not a validated extreme-weather accuracy metric."}
    all_result["ground_truth"] = test["y"]
    all_result["injected_fault_type"] = test["types"]
    all_result["series"] = ["authentic"] * n + ["injected copy"] * n
    all_result.drop(columns="evidence").to_csv(REPORTS / "test_predictions.csv", index=False)
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), model="XGBoost binary classifier", model_config=MODEL_CONFIG,
                    feature_columns=list(tr["X"].columns), threshold=threshold,
                    score_note="Uncalibrated model score; not a confidence probability.",
                    data_sha256=source["sha256"], source_records=len(original), source_description=source["source"],
                    split={name: {"original_records": len(g), "start": str(g.timestamp.min()), "end": str(g.timestamp.max())} for name, g in splits.items()},
                    injection_seeds={"train": 42, "validation": 43, "test": 44},
                    training_samples=len(tr["X"]), feature_importance=dict(sorted(zip(tr["X"].columns, map(float, model.feature_importances_)), key=lambda kv: -kv[1])),
                    context_profiles={city: {k: v for k, v in p.items() if k not in ("scaler", "neighbors")} for city, p in profiles.items()},
                    versions=dict(python=platform.python_version(), machine=platform.machine(), system=platform.platform(),
                                  xgboost=xgb.__version__, sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__))
    model.save_model(MODELS / "xgboost_model.json")
    joblib.dump(profiles, MODELS / "context.joblib")
    metadata["model_sha256"] = sha256(MODELS / "xgboost_model.json")
    metadata["context_sha256"] = sha256(MODELS / "context.joblib")
    (MODELS / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2))
    # Prove saved model predictions reproduce the in-memory model.
    from predict import load_artifacts
    reloaded, _, _ = load_artifacts()
    np.testing.assert_allclose(reloaded.predict_proba(test["X"].iloc[:100])[:, 1], scores[:100], rtol=1e-7)
    print(json.dumps({k: {m: v for m, v in report[k].items() if m in ("accuracy", "precision", "recall", "f1", "false_positive_rate")} for k in ("xgboost", "xgboost_with_qc", "threshold_baseline", "context_policy")}, indent=2))
    print("Saved model, local context profiles, feature contract, metrics and full injection audit. Reload check passed.")
    return report


if __name__ == "__main__":
    train()
