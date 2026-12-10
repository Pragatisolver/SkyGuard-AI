"""Unit/integration tests use authentic cached rows; no synthetic weather fallback."""
import json
import numpy as np
import pandas as pd
import pytest
import requests
from config import CITIES, DATA, REPORTS, SENSORS, UNITS, FAULTS
from download_data import load_verified, parse_hourly, fetch_current, current_with_cache, request_json
from preprocessing import prepare, make_features, split_chronologically, quality_report
from anomaly_injection import inject_fault, inject_partition, labels_for
from predict import load_artifacts, predict
from context_engine import FAULT, NORMAL, UNCERTAIN, sensor_health, threshold_detector


@pytest.fixture(scope="session")
def historical_data():
    return load_verified()[0]


@pytest.fixture(scope="session")
def model_artifacts():
    return load_artifacts()


@pytest.fixture
def sample(historical_data):
    return historical_data[historical_data.location == "New Delhi"].tail(192).reset_index(drop=True)


def test_authentic_download_quality(historical_data):
    report = quality_report(historical_data)
    assert len(historical_data) == 78912
    assert report["non_hourly_intervals"] == 0
    assert not any(report["missing"].values())
    assert not any(report["invalid"].values())
    assert set(historical_data.location) == set(CITIES)
    for _, group in historical_data.groupby("location"):
        assert len(group) == 26304
        assert ((group.timestamp.dt.month == 2) & (group.timestamp.dt.day == 29)).sum() == 24


def test_global_split_no_overlap(historical_data):
    parts = split_chronologically(historical_data)
    assert parts["train"].timestamp.max() < parts["validation"].timestamp.min()
    assert parts["validation"].timestamp.max() < parts["test"].timestamp.min()
    assert sum(map(len, parts.values())) == len(historical_data)
    sets = [set(zip(g.location, g.timestamp)) for g in parts.values()]
    assert sets[0].isdisjoint(sets[1]) and sets[1].isdisjoint(sets[2]) and sets[0].isdisjoint(sets[2])


def test_features_are_causal_and_same_for_streaming(sample):
    f = make_features(sample)
    prefix = make_features(sample.iloc[:100])
    pd.testing.assert_frame_equal(f.iloc[:100], prefix)
    changed_future = sample.copy()
    changed_future.loc[100:, list(SENSORS)] = -999
    pd.testing.assert_frame_equal(make_features(changed_future).iloc[:100], prefix)
    changed_current = sample.copy()
    changed_current.loc[99, "temperature"] += 20
    assert make_features(changed_current).loc[99, "temperature_mean"] == f.loc[99, "temperature_mean"]
    assert not any("label" in c or "original" in c or "fault_type" in c for c in f.columns)


def test_location_boundaries(historical_data):
    sample = historical_data.groupby("location").head(80)
    f = make_features(sample)
    for i in [0, 80, 160]:
        assert pd.isna(f.loc[i, "temperature_previous"])
        assert f.loc[i, "temperature_history_count"] == 0


@pytest.mark.parametrize("kind", FAULTS)
def test_injection_audit_and_preservation(sample, kind):
    original = sample.copy(deep=True)
    out, audit = inject_fault(sample, "temperature", kind, 100, 12, 12.)
    pd.testing.assert_frame_equal(sample, original)
    np.testing.assert_allclose(audit.original_reading, sample.loc[100:111, "temperature"], equal_nan=True)
    np.testing.assert_allclose(audit.modified_reading, out.loc[100:111, "temperature"], equal_nan=True)
    y, labels = labels_for(out, audit)
    assert y.sum() == audit.label.sum() and y.sum() > 0
    assert np.all(labels[y == 1] == kind)
    pd.testing.assert_frame_equal(out.loc[:, ["pressure", "humidity"]], sample.loc[:, ["pressure", "humidity"]])


def test_reproducible_injection(sample):
    a, loga = inject_partition(sample, seed=21)
    b, logb = inject_partition(sample, seed=21)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(loga, logb)


def test_no_change_is_not_labelled(sample):
    out, audit = inject_fault(sample, "temperature", "bias", 50, 12, 0)
    assert not audit.label.any()
    assert not labels_for(out, audit)[0].any()


def test_duplicates_and_units_are_rejected(sample):
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(pd.concat([sample, sample.iloc[:1]]))
    with pytest.raises(ValueError, match="units"):
        prepare(sample, {**UNITS, "pressure": "Pa"})
    sample.loc[0, "timestamp"] = pd.NaT
    with pytest.raises(ValueError, match="timestamp"):
        prepare(sample)


def test_gap_resets_lag_and_persistence(sample):
    sample.loc[60:, "timestamp"] += pd.Timedelta(hours=5)
    f = make_features(sample)
    assert f.loc[60, "gap"] == 1
    assert pd.isna(f.loc[60, "temperature_previous"])
    assert f.loc[60, "humidity_identical"] == 1


@pytest.mark.parametrize("sensor", SENSORS)
@pytest.mark.parametrize("kind", ["missing", "invalid"])
def test_quality_failures_genuinely_predict(sample, model_artifacts, sensor, kind):
    modified, _ = inject_fault(sample, sensor, kind, len(sample)-1, 1, 5)
    result, features = predict(modified, model_artifacts)
    assert result.iloc[-1].decision == FAULT
    assert sensor in result.iloc[-1].affected_sensor
    assert np.isfinite(result.iloc[-1].model_score)
    assert features.iloc[-1][sensor + ("_missing" if kind == "missing" else "_invalid")] == 1


def test_all_missing_and_infinite_do_not_crash(sample, model_artifacts):
    sample.loc[sample.index[-1], list(SENSORS)] = np.nan
    result, _ = predict(sample, model_artifacts)
    assert result.iloc[-1].decision == FAULT
    sample.loc[sample.index[-1], "temperature"] = np.inf
    result, _ = predict(sample, model_artifacts)
    assert result.iloc[-1].decision == FAULT


def test_55_is_not_automatically_invalid(sample, model_artifacts):
    sample.loc[sample.index[-1], "temperature"] = 55.
    result, f = predict(sample, model_artifacts)
    assert f.iloc[-1].temperature_invalid == 0
    short, _ = predict(sample.tail(1), model_artifacts)
    assert short.iloc[-1].decision == UNCERTAIN
    assert "quality-control failure" not in result.iloc[-1].reason.lower()


def test_unknown_location_and_short_context_abstain(sample, model_artifacts):
    sample["location"] = "Unseen location"
    result, _ = predict(sample, model_artifacts)
    assert result.iloc[-1].decision == UNCERTAIN


def test_artifacts_schema_and_reloaded_predictions(sample, model_artifacts):
    result, f = predict(sample, model_artifacts)
    second, _ = predict(sample, load_artifacts())
    assert len(f.columns) == 62
    np.testing.assert_array_equal(result.model_score, second.model_score)
    assert list(f.columns) == model_artifacts[1]["feature_columns"]


def test_download_failures_are_explicit(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("test: network unavailable")
    monkeypatch.setattr(requests.Session, "get", fail)
    with pytest.raises(RuntimeError, match="no synthetic fallback"):
        request_json("https://archive-api.open-meteo.com/v1/archive", {})


def test_current_uses_context_and_excludes_future(monkeypatch, sample):
    now = sample.timestamp.iloc[-5] + pd.Timedelta(minutes=15)
    units = dict(zip(["temperature_2m", "surface_pressure", "relative_humidity_2m"], UNITS.values()))
    payload = dict(hourly_units=units, current_units=units, latitude=28.5, longitude=77.25,
        hourly={"time": sample.timestamp.dt.strftime("%Y-%m-%dT%H:%M").tolist(),
                "temperature_2m": sample.temperature.tolist(), "surface_pressure": sample.pressure.tolist(), "relative_humidity_2m": sample.humidity.tolist()},
        current={"time": now.isoformat(), "temperature_2m": 25., "surface_pressure": 995., "relative_humidity_2m": 55.})
    monkeypatch.setattr("download_data.request_json", lambda *args: (payload, "https://api.open-meteo.com/v1/forecast"))
    frame, meta = fetch_current("New Delhi", *CITIES["New Delhi"])
    assert frame.timestamp.max() == now
    assert len(frame) > 48
    assert frame.iloc[-1].temperature == 25.
    assert make_features(frame).iloc[-1]["gap"] == 0
    assert not frame.duplicated(["location", "timestamp"]).any()
    assert meta["source"].startswith("Open-Meteo Forecast")


def test_api_failure_uses_only_verified_stale_cache(monkeypatch, sample, tmp_path):
    metadata = dict(source="test fixture from authentic cached observations", units=UNITS, records=len(sample), timestamp=str(sample.timestamp.max()), stale=False)
    monkeypatch.setattr("download_data.fetch_current", lambda *args: (sample, metadata.copy()))
    current_with_cache("New Delhi", *CITIES["New Delhi"], cache_dir=tmp_path)
    def fail(*args):
        raise RuntimeError("offline test")
    monkeypatch.setattr("download_data.fetch_current", fail)
    cached, meta = current_with_cache("New Delhi", *CITIES["New Delhi"], cache_dir=tmp_path)
    assert meta["stale"] and "offline test" in meta["fetch_error"]
    assert len(cached) == len(sample)
    with pytest.raises(RuntimeError, match="No verified current cache"):
        current_with_cache("Mumbai", *CITIES["Mumbai"], cache_dir=tmp_path)
    path = next(tmp_path.glob("*.csv"))
    path.write_text("corrupted cache")
    with pytest.raises(ValueError, match="checksum"):
        current_with_cache("New Delhi", *CITIES["New Delhi"], cache_dir=tmp_path)


def test_health_comes_from_recent_results(sample, model_artifacts):
    modified, _ = inject_fault(sample, "humidity", "invalid", len(sample)-8, 8)
    result, _ = predict(modified, model_artifacts)
    health = sensor_health(result)
    assert health["humidity"]["status"] == "Fault suspected"
    assert health["humidity"]["consecutive_faults"] == 8
    assert health["humidity"]["fault_frequency"] == pytest.approx(8/24)
    for row in result.tail(8).evidence:
        for evidence in row:
            assert evidence["expected_low"] <= evidence["expected_high"]


def test_saved_metrics_recompute_from_predictions():
    from train_model import metrics
    frame = pd.read_csv(REPORTS / "test_predictions.csv")
    saved = json.loads((REPORTS / "metrics.json").read_text())
    actual = metrics(frame.ground_truth.to_numpy(), (frame.model_score >= saved["threshold"]).to_numpy(dtype=int), frame.injected_fault_type.to_numpy())
    assert actual == saved["xgboost"]
    assert saved["threshold"] == max(saved["validation_threshold_search"], key=lambda x: (x["f1"], x["threshold"]))["threshold"]


def test_offline_historical_inference(monkeypatch, sample, model_artifacts):
    def deny(*args, **kwargs):
        raise AssertionError("Offline inference attempted network access")
    monkeypatch.setattr(requests.Session, "request", deny)
    result, _ = predict(sample, model_artifacts)
    assert len(result) == len(sample)


def test_streamlit_historical_and_simulation_buttons(monkeypatch):
    from streamlit.testing.v1 import AppTest
    def deny(*args, **kwargs):
        raise AssertionError("Historical/simulation dashboard attempted network")
    monkeypatch.setattr(requests.Session, "request", deny)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert len(app.metric) >= 3
    def select(label, value):
        next(x for x in app.selectbox if x.label == label).select(value).run()
        assert not app.exception
    def click(label):
        next(x for x in app.button if x.label == label).click().run()
        assert not app.exception
    select("Location", "Agartala")
    select("Location", "Mumbai")
    select("Location", "New Delhi")
    app.slider(key="replay_hour").set_value(20).run()
    click("Advance one hour")
    assert app.slider(key="replay_hour").value == 21
    select("Operating mode", "Simulation mode")
    select("Demonstration scenario", "Invalid humidity")
    click("Inject Anomaly")
    assert app.session_state["pending"]
    assert app.session_state["detection"] is None
    assert app.session_state["active_data"].iloc[-1].humidity > 100
    click("Run Detection")
    assert app.session_state["detection"].iloc[-1].decision == FAULT
    assert not app.session_state["pending"]
    assert any(x.label == "Download anomaly history CSV" for x in app.get("download_button"))
    click("Reset Simulation")
    assert app.session_state["audit"].empty
    assert app.session_state["active_data"].iloc[-1].humidity <= 100
    for scenario in ["Temperature spike", "Frozen humidity", "Pressure drift", "Missing reading", "Naturally unusual weather", "Uncertain: limited history", "55°C temperature example"]:
        select("Demonstration scenario", scenario)
        click("Inject Anomaly")
        click("Run Detection")
        assert len(app.session_state["detection"]) > 0
    select("Evaluation system", "Final context policy")
    select("Evaluation system", "Traditional thresholds")


def test_streamlit_current_failure(monkeypatch):
    from streamlit.testing.v1 import AppTest
    def fail(*args, **kwargs):
        raise RuntimeError("Simulated API outage; no verified current cache")
    monkeypatch.setattr("download_data.current_with_cache", fail)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    next(x for x in app.selectbox if x.label == "Operating mode").select("Current weather").run()
    assert not app.exception
    assert any("Simulated API outage" in e.value for e in app.error)


def test_streamlit_current_controls_and_simulation(monkeypatch, historical_data):
    """UI transport fixture uses real historical rows; live calls are verified separately."""
    from streamlit.testing.v1 import AppTest
    calls = []
    def fixture(city, lat, lon):
        calls.append(city)
        rows = historical_data[historical_data.location == (city if city in CITIES else "New Delhi")].tail(100).copy()
        rows["location"] = city
        rows = rows.reset_index(drop=True)
        return rows, dict(source="Test fixture: authentic historical rows", timestamp=str(rows.timestamp.max()),
                          retrieved_at=str(rows.timestamp.max()), stale=False)
    monkeypatch.setattr("download_data.current_with_cache", fixture)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    next(x for x in app.selectbox if x.label == "Operating mode").select("Current weather").run()
    assert not app.exception
    for city in ["Agartala", "Mumbai", "Custom coordinates"]:
        next(x for x in app.selectbox if x.label == "Location").select(city).run()
        assert not app.exception
    next(x for x in app.number_input if x.label == "Latitude").set_value(26.).run()
    next(x for x in app.number_input if x.label == "Longitude").set_value(80.).run()
    assert app.session_state["detection"].iloc[-1].decision == UNCERTAIN
    next(x for x in app.button if x.label == "Refresh current weather").click().run()
    assert not app.exception
    next(x for x in app.selectbox if x.label == "Location").select("New Delhi").run()
    next(x for x in app.selectbox if x.label == "Operating mode").select("Simulation mode").run()
    next(x for x in app.radio if x.label == "Simulation source").set_value("Current weather").run()
    next(x for x in app.selectbox if x.label == "Demonstration scenario").select("Missing reading").run()
    next(x for x in app.button if x.label == "Inject Anomaly").click().run()
    next(x for x in app.button if x.label == "Run Detection").click().run()
    assert not app.exception
    assert app.session_state["detection"].iloc[-1].decision == FAULT
    assert "Agartala" in calls and "Mumbai" in calls
