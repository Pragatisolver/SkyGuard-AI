"""Load saved artifacts once and run the exact training feature contract."""
import json
import joblib
import xgboost as xgb
from config import MODELS
from preprocessing import prepare, make_features
from context_engine import decide
from download_data import sha256


def load_artifacts(directory=MODELS):
    metadata = json.loads((directory / "model_metadata.json").read_text())
    for filename, key in [("xgboost_model.json", "model_sha256"), ("context.joblib", "context_sha256")]:
        if sha256(directory / filename) != metadata[key]:
            raise ValueError(f"Artifact checksum mismatch: {filename}")
    model = xgb.XGBClassifier()
    model.load_model(directory / "xgboost_model.json")
    context = joblib.load(directory / "context.joblib")  # Load only your trusted local artifact.
    if list(model.get_booster().feature_names) != metadata["feature_columns"]:
        raise ValueError("Model and feature schema do not match. Rebuild artifacts together.")
    return model, metadata, context


def predict(frame, artifacts=None):
    model, metadata, context = artifacts or load_artifacts()
    raw = prepare(frame)
    features = make_features(raw)
    if list(features.columns) != metadata["feature_columns"]:
        raise ValueError("Inference feature schema changed; retrain with the current preprocessing pipeline.")
    scores = model.predict_proba(features)[:, 1]
    return decide(raw, features, scores, context, metadata["threshold"]), features
