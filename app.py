"""SkyGuard AI: local Streamlit UI, cached data and saved CPU model."""
import html
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import DATA, MODELS, REPORTS, CITIES, SENSORS, UNITS, FAULTS, BOUNDS
from download_data import load_verified, current_with_cache
from predict import predict, load_artifacts
from context_engine import NORMAL, FAULT, EXTREME, UNCERTAIN, sensor_health
from scenarios import SCENARIOS, PRESETS, apply_scenario

st.set_page_config(page_title="SkyGuard AI · Weather Monitor", page_icon="🌤️", layout="wide")
st.markdown("""<style>
.stApp{background:radial-gradient(ellipse at 85% 0%,#102c452e,transparent 48%),#081421}
.block-container{padding:4.2rem 2.4rem 2rem;max-width:1440px}
[data-testid="stHeader"]{background:#081421e8}
[data-testid="stAppDeployButton"]{display:none}
[data-testid="stSidebar"]{background:#0c1b2b;border-right:1px solid #22364b}
[data-testid="stSidebar"] h3{font-size:1.12rem;letter-spacing:-.2px}
h1,h2,h3{letter-spacing:-.5px}
h3{font-size:1.2rem!important}
.brand-header{display:flex;align-items:center;justify-content:space-between;gap:20px;padding:4px 0 24px;border-bottom:1px solid #23374b;margin-bottom:4px}
.brand-lockup{display:flex;gap:15px;align-items:center}
.brand-icon{width:52px;height:52px;display:grid;place-items:center;border:1px solid #3285b870;border-radius:15px;background:linear-gradient(145deg,#16456b,#102439);color:#79cbff;font-size:2rem;line-height:1}
.brand-header h1{font-size:2.05rem!important;line-height:1.15;font-weight:750;padding:0!important;margin:0!important;letter-spacing:-.8px}
.brand-description{color:#90a8c1;font-size:.9rem;margin-top:7px}
.header-tag{color:#a5bdd6;font-size:.75rem;border:1px solid #2c435b;border-radius:999px;padding:8px 13px;white-space:nowrap}
.observation-bar{display:flex;justify-content:space-between;align-items:center;gap:18px;margin:7px 0 2px}
.location-name{font-size:1.35rem;font-weight:650;color:#eef5ff;letter-spacing:-.3px}
.mode-badge{display:inline-flex;align-items:center;gap:7px;border:1px solid #30618b;border-radius:6px;background:#173b5a60;color:#92caff;padding:4px 9px;font-size:.72rem;margin-left:12px;vertical-align:middle}
.time-block{text-align:right;font-size:.84rem;color:#d2e2f3}
.small-label{display:block;color:#7e97b1;font-size:.67rem;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px}
[data-testid="stCaptionContainer"]{color:#8fa6bf}
[data-testid="stMetric"]{background:#102236;border:1px solid #263b52;border-radius:12px;padding:16px 18px}
[data-testid="stMetricValue"]{font-size:1.8rem;font-weight:600;letter-spacing:-.5px}
[class*="st-key-weather_card_"]{background:linear-gradient(145deg,#13283d,#0e1f31);border:1px solid #294057;border-radius:15px;padding:20px 21px 14px;box-shadow:0 8px 25px #00000012}
[class*="st-key-weather_card_"] [data-testid="stMetric"]{background:transparent;border:0;padding:0}
[class*="st-key-weather_card_"] [data-testid="stMetricValue"]{font-size:2.35rem;letter-spacing:-1px;font-weight:650}
[class*="st-key-weather_card_"] [data-testid="stMetricLabel"]{color:#c7d9e9;font-size:.88rem}
.st-key-weather_card_temperature{border-top:3px solid #f4b76b}
.st-key-weather_card_pressure{border-top:3px solid #a99bff}
.st-key-weather_card_humidity{border-top:3px solid #65cddd}
.sensor-note{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:.73rem;color:#9cb3ca;padding-top:2px}
.status{display:flex;gap:14px;align-items:flex-start;border:1px solid #2b4459;border-left:3px solid var(--status-color);border-radius:12px;padding:18px 20px;margin:5px 0 8px;background:linear-gradient(100deg,#102638,#0d1f30)}
.status-dot{flex-shrink:0;height:9px;width:9px;border-radius:50%;background:var(--status-color);box-shadow:0 0 0 5px color-mix(in srgb,var(--status-color) 12%,transparent);margin:7px 4px 0 0}
.status-title{color:var(--status-color);font-size:.85rem;font-weight:700;letter-spacing:.3px}
.status-detail{color:#adc1d5;font-size:.85rem;line-height:1.65;margin-top:5px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:6px;background:#0d1f30;border:1px solid #23384d;border-radius:10px;padding:5px;margin:5px 0 16px}
[data-testid="stTabs"] [data-baseweb="tab"]{height:38px;border-radius:7px;padding:0 17px;color:#9fb5cc}
[data-testid="stTabs"] [aria-selected="true"]{background:#1b3953;color:#edf6ff!important}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],[data-testid="stTabs"] [data-baseweb="tab-border"]{display:none}
.window-summary{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 15px}
.window-stat{border:1px solid #243d53;border-radius:7px;padding:6px 10px;font-size:.74rem;color:#9bb1c9;background:#0c1c2c}
.window-stat b{color:#e0edfa;font-weight:650;margin-right:4px}
.st-key-signal_charts{background:#0d1e2f;border:1px solid #24394e;border-radius:14px;padding:8px 16px}
.footer{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;border-top:1px solid #23374b;color:#7f98b0;font-size:.73rem;padding-top:18px;margin-top:25px;line-height:1.7}
@media(max-width:760px){.block-container{padding:4rem 1rem 1.5rem}.header-tag{display:none}.brand-header h1{font-size:1.7rem!important}.brand-icon{width:44px;height:44px}.brand-description{font-size:.76rem}.observation-bar{align-items:flex-start;flex-direction:column;gap:10px}.time-block{text-align:left}.mode-badge{margin-left:8px}.st-key-signal_charts{padding:6px}[data-testid="stTabs"] [data-baseweb="tab"]{padding:0 10px}}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="brand-header"><div class="brand-lockup"><div class="brand-icon" aria-hidden="true">☁</div><div><h1>SkyGuard AI</h1><div class="brand-description">Intelligent weather anomaly detection</div></div></div><div class="header-tag">Weather monitoring workspace</div></div>', unsafe_allow_html=True)


@st.cache_data
def historical():
    return load_verified()


@st.cache_resource
def artifacts():
    return load_artifacts()


@st.cache_data(ttl=600)
def live(city, lat, lon):
    return current_with_cache(city, lat, lon)


if not (DATA / "historical_weather.csv").exists() or not (MODELS / "model_metadata.json").exists():
    st.info("First run: download authentic weather data, then train the model once.")
    st.code("python download_data.py\npython train_model.py\nstreamlit run app.py", language="bash")
    st.stop()
try:
    full, provenance = historical()
    model_artifacts = artifacts()
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Saved data/model could not be verified: {exc}")
    st.stop()
_, metadata, _ = model_artifacts
with st.sidebar:
    st.markdown("### Monitoring controls")
    st.caption("Choose a location and explore its weather signals.")
    mode = st.selectbox("Operating mode", ["Historical replay", "Current weather", "Simulation mode"])
    base_mode = st.radio("Simulation source", ["Historical replay", "Current weather"]) if mode == "Simulation mode" else mode
    cities = list(CITIES) + (["Custom coordinates"] if base_mode == "Current weather" else [])
    city = st.selectbox("Location", cities)
    lat, lon = CITIES.get(city, (28.6139, 77.209))
    if city == "Custom coordinates":
        lat = st.number_input("Latitude", min_value=-90., max_value=90., value=lat, format="%.4f")
        lon = st.number_input("Longitude", min_value=-180., max_value=180., value=lon, format="%.4f")
        city = f"Custom ({lat:.4f}, {lon:.4f})"
        st.caption("Unseen locations require local training; valid readings are sent for review.")
    scenario = st.selectbox("Demonstration scenario", SCENARIOS) if mode == "Simulation mode" else "Normal weather"
    st.divider()
    st.caption(f"{provenance['records']:,} authentic historical records • {len(metadata['feature_columns'])} model features")
    st.caption("CPU XGBoost · Saved model loaded once · No training on dashboard launch")

if base_mode == "Historical replay":
    city_data = full[full.location == city].reset_index(drop=True)
    if city_data.empty:
        st.warning("This location is not in the downloaded cache. Download it or choose an available city.")
        st.stop()
    with st.sidebar:
        test_start = pd.Timestamp(metadata["split"]["test"]["start"])
        def advance_hour():
            next_hour = min(pd.Timestamp(st.session_state.replay_date, tz="UTC") + pd.Timedelta(hours=st.session_state.replay_hour + 1), city_data.timestamp.max())
            st.session_state.replay_date = next_hour.date()
            st.session_state.replay_hour = next_hour.hour
        date = st.date_input("Replay date (UTC)", value=city_data.timestamp.max().date(),
                             min_value=test_start.date(), max_value=city_data.timestamp.max().date(), key="replay_date")
        hour = st.slider("Replay hour (UTC)", 0, 23, 23, key="replay_hour")
        at_end = pd.Timestamp(date, tz="UTC") + pd.Timedelta(hours=hour) >= city_data.timestamp.max()
        st.button("Advance one hour", on_click=advance_hour, disabled=at_end)
        st.caption("Replay is restricted to the held-out period after training and validation.")
    end = pd.Timestamp(date, tz="UTC") + pd.Timedelta(hours=hour)
    end = max(end, test_start)
    if scenario in ("Naturally unusual weather", "Normal weather") and mode == "Simulation mode" and city == "New Delhi" and (REPORTS / "demo_results.json").exists():
        examples = json.loads((REPORTS / "demo_results.json").read_text())["examples"]
        end = pd.Timestamp(examples.get("unusual" if scenario == "Naturally unusual weather" else "normal", str(end)))
    base = city_data[city_data.timestamp <= end].tail(192).reset_index(drop=True)
    source_meta = dict(source=provenance["source"], stale=False)
else:
    with st.sidebar:
        if st.button("Refresh current weather"):
            live.clear()
    try:
        with st.spinner("Retrieving current estimates and past-only context…"):
            base, source_meta = live(city, lat, lon)
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        st.error(str(exc))
        st.info("Choose Historical replay or Simulation mode with historical data to continue offline.")
        st.stop()
    if source_meta.get("stale"):
        st.warning(f"STALE CACHE — live refresh failed. Showing previously downloaded estimates from {source_meta['timestamp']}. {source_meta.get('fetch_error', '')}")
    else:
        st.caption(f"Retrieved {source_meta['retrieved_at']} · 10-minute request cache")
    st.caption("Live forecasts and historical reanalysis differ. Current-mode accuracy has not been validated on physical stations.")

signature = (mode, base_mode, city, str(base.timestamp.min()), str(base.timestamp.max()), scenario, source_meta.get("retrieved_at"))
if st.session_state.get("data_signature") != signature:
    st.session_state.update(data_signature=signature, active_data=base.copy(), audit=pd.DataFrame(), pending=False)
    st.session_state["detection"], st.session_state["features"] = predict(base, model_artifacts)

if mode == "Simulation mode":
    with st.expander("Anomaly simulator", expanded=True):
        st.caption("Controlled faults modify an in-memory copy. The audit label is never passed into the model.")
        cols = st.columns(4)
        sensor = cols[0].selectbox("Sensor", SENSORS)
        fault = cols[1].selectbox("Anomaly type", FAULTS)
        magnitude = cols[2].number_input("Magnitude (sensor units)", value=18., min_value=-100., max_value=200., step=1.)
        duration = cols[3].slider("Duration (readings)", 1, 48, 12)
        if scenario in PRESETS:
            ps, pf, pm, pdur = PRESETS[scenario]
            st.caption(f"Preset overrides custom controls: {ps}, {pf}, magnitude {pm:g}, {pdur} readings.")
        elif scenario == "55°C temperature example":
            st.caption("Sets the final temperature to 55°C. Physical screening alone does not flag this temperature; inference considers its surrounding observations.")
        elif scenario == "Naturally unusual weather":
            st.caption("Loads an unmodified held-out reanalysis example selected from measured results. This is not confirmation of a real extreme event.")
        if fault in ("stuck", "missing") and scenario == "Custom fault":
            st.caption("Magnitude is unused for stuck/missing faults. Duration counts observations.")
        b1, b2, b3 = st.columns(3)
        if b1.button("Inject Anomaly", type="primary"):
            modified, audit = apply_scenario(base, scenario, sensor, fault, magnitude, duration)
            st.session_state.update(active_data=modified, audit=audit, pending=True, detection=None, features=None)
        if b2.button("Run Detection"):
            st.session_state["detection"], st.session_state["features"] = predict(st.session_state.active_data, model_artifacts)
            st.session_state.pending = False
        if b3.button("Reset Simulation"):
            st.session_state.update(active_data=base.copy(), audit=pd.DataFrame(), pending=False)
            st.session_state["detection"], st.session_state["features"] = predict(base, model_artifacts)

active = st.session_state.active_data
results, features = st.session_state.detection, st.session_state.features
latest = active.iloc[-1]
st.markdown(f'<div class="observation-bar"><div><span class="location-name">{html.escape(city)}</span><span class="mode-badge">{html.escape(mode)}</span></div><div class="time-block"><span class="small-label">Last observation · UTC</span>{latest.timestamp:%d %b %Y &nbsp; · &nbsp; %H:%M}</div></div>', unsafe_allow_html=True)
st.caption(source_meta["source"])
cards = st.columns(3)
SENSOR_COLORS = {"temperature": "#f4b76b", "pressure": "#a99bff", "humidity": "#65cddd"}
for c, s, label in zip(cards, SENSORS, ["Temperature", "Atmospheric pressure", "Relative humidity"]):
    value = latest[s]
    previous = active.iloc[-2][s] if len(active) > 1 else float("nan")
    trend = [None if pd.isna(v) else float(v) for v in active[s].tail(24)]
    change = f"{value - previous:+.1f} {UNITS[s]} since previous reading" if pd.notna(value) and pd.notna(previous) else "Change unavailable"
    with c.container(key=f"weather_card_{s}"):
        st.metric(label, "Missing" if pd.isna(value) else f"{value:.1f} {UNITS[s]}")
        sparkline = go.Figure(go.Scatter(x=active.timestamp.tail(24), y=trend, mode="lines",
                                       line=dict(color=SENSOR_COLORS[s], width=2), connectgaps=False))
        sparkline.update_layout(height=56, margin=dict(l=0,r=0,t=3,b=3),
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False)
        st.plotly_chart(sparkline, width="stretch", key=f"trend_{s}", config={"staticPlot": True, "displayModeBar": False})
        st.markdown(f'<div class="sensor-note"><span>{html.escape(change)}</span><span style="color:#748ea8">Last {len(trend)} readings</span></div>', unsafe_allow_html=True)
COLORS = {NORMAL: "#38d597", FAULT: "#ff6577", EXTREME: "#55adff", UNCERTAIN: "#ffb454"}
if results is not None:
    result = results.iloc[-1]
    color = COLORS[result.decision]
    st.markdown(f'<div class="status" style="--status-color:{color}"><span class="status-dot" aria-hidden="true"></span><div><div class="status-title">{result.decision}</div><div class="status-detail">{html.escape(result.reason)}</div></div></div>', unsafe_allow_html=True)
else:
    st.warning("Simulation changed. Press Run Detection to calculate model predictions; previous results have been cleared.")

monitor, performance, history = st.tabs(["Weather & detection", "Model performance", "Anomaly history"])
with monitor:
    st.subheader("Weather signals")
    visible = active.tail(72)
    if results is not None:
        recent = results.loc[visible.index]
        summary = [(len(visible), "observations"), (int(recent.decision.eq(FAULT).sum()), "probable faults"),
                   (int(recent.decision.eq(UNCERTAIN).sum()), "need review"), (int(recent.decision.eq(EXTREME).sum()), "plausible extremes")]
        st.markdown('<div class="window-summary">' + ''.join(f'<span class="window-stat"><b>{count}</b> {label}</span>' for count, label in summary) + '</div>', unsafe_allow_html=True)
    chart_panel = st.container(key="signal_charts")
    for s, label in zip(SENSORS, ["Temperature", "Atmospheric pressure", "Relative humidity"]):
        chart = go.Figure()
        if features is not None:
            f = features.loc[visible.index]
            spread = (f[s + "_std"] * 3).clip(lower={"temperature": 1.5, "pressure": 1., "humidity": 6.}[s])
            chart.add_trace(go.Scatter(x=visible.timestamp, y=(f[s+"_mean"]+spread).clip(*BOUNDS[s]), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            chart.add_trace(go.Scatter(x=visible.timestamp, y=(f[s+"_mean"]-spread).clip(*BOUNDS[s]), mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(62,145,233,.12)", name="Recent reference band"))
            chart.add_trace(go.Scatter(x=visible.timestamp, y=f[s+"_mean"], line=dict(color="#718baa", dash="dot"), name="Past 24h mean"))
        chart.add_trace(go.Scatter(x=visible.timestamp, y=visible[s], name=label, mode="lines", line=dict(color=SENSOR_COLORS[s], width=2.3), connectgaps=False))
        if results is not None:
            shown = results.loc[visible.index]
            flagged = shown.decision.eq(FAULT) & shown.affected_sensor.str.contains(s)
            chart.add_trace(go.Scatter(x=visible.loc[flagged, "timestamp"], y=visible.loc[flagged, s], mode="markers", marker=dict(color="#ff6577", size=8), name="Probable fault"))
            missing = flagged & visible[s].isna()
            if missing.any():
                chart.add_trace(go.Scatter(x=visible.loc[missing, "timestamp"], y=features.loc[visible.index[missing], s+"_mean"], mode="markers", marker=dict(color="#ff6577", size=11, symbol="x"), name="Missing (marker at baseline)"))
        chart.update_layout(title=dict(text=f"{label} <span style='color:#7e97b1'>/ {UNITS[s]}</span>", font=dict(size=14)),
                            height=265, margin=dict(l=8,r=8,t=48,b=42),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#9fb5ca", size=11),
                            xaxis=dict(showgrid=False, zeroline=False), yaxis=dict(gridcolor="#21384b", zeroline=False),
                            legend=dict(orientation="h", y=-.22, x=0, font=dict(size=10)),
                            hovermode="x unified", hoverlabel=dict(bgcolor="#172f45", font_size=12))
        chart_panel.plotly_chart(chart, width="stretch", key=f"chart_{s}", config={"displaylogo": False})
    st.caption("Reference band = past 24-hour mean ± max(3 standard deviations, sensor-specific floor), bounded by physical screens. Descriptive band, not a calibrated forecast interval. Raw readings are never clipped. All chart timestamps are UTC.")
    if results is not None:
        st.subheader("Detection evidence")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Affected sensor", result.affected_sensor)
        d2.metric("Model score", f"{result.model_score:.3f}")
        d3.metric("Severity", result.severity)
        d4.metric("Decision threshold", f"{metadata['threshold']:.3f}")
        st.caption("Uncalibrated XGBoost score, not a confidence probability. Fault types below are evidence-based hypotheses, not multiclass model predictions.")
        st.write(f"**Probable type:** {result.probable_fault_type}")
        st.write(f"**Recommended action:** {result.recommended_action}")
        st.dataframe(pd.DataFrame(result.evidence)[["sensor", "observed", "expected_low", "expected_high", "deviation", "rate", "identical"]].round(2), hide_index=True, width="stretch")
        st.subheader("Sensor health · last 24 observations")
        for col, (s, health) in zip(st.columns(3), sensor_health(results).items()):
            col.metric(s.title(), health["status"])
            col.caption(f"{health['fault_frequency']:.0%} flagged · {health['consecutive_faults']} consecutive · {health['observations']} observations")
    if not st.session_state.audit.empty:
        with st.expander("Simulation ground truth — audit only"):
            st.dataframe(st.session_state.audit, hide_index=True, width="stretch")
            st.download_button("Download injection audit", st.session_state.audit.to_csv(index=False), "simulation_audit.csv", "text/csv")
with performance:
    st.subheader("Measured held-out performance")
    metric_path = REPORTS / "metrics.json"
    if metric_path.exists():
        measured = json.loads(metric_path.read_text())
        st.caption(measured["evaluation"])
        options = {"XGBoost + explicit QC": "xgboost_with_qc", "XGBoost only": "xgboost", "Traditional thresholds": "threshold_baseline", "Final context policy": "context_policy"}
        choice = st.selectbox("Evaluation system", list(options))
        m = measured[options[choice]]
        for c, key in zip(st.columns(5), ["accuracy", "precision", "recall", "f1", "false_positive_rate"]):
            c.metric(key.replace("_", " ").title(), f"{m[key]:.2%}")
        cm = go.Figure(go.Heatmap(z=m["confusion_matrix"], x=["Predicted normal", "Predicted fault"], y=["Actual normal", "Actual fault"], text=m["confusion_matrix"], texttemplate="%{text}", colorscale="Blues", showscale=False))
        cm.update_layout(height=300, margin=dict(t=10,b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(cm, width="stretch")
        st.caption(f"{m['records']:,} test rows · {m['positives']:,} injected positive rows. Clean and corrupted copies stay within the same partition.")
        if "uncertain_rate" in m:
            st.warning(f"Abstention rate: {m['uncertain_rate']:.2%}. {m['scoring_note']}")
        st.dataframe(pd.DataFrame(m["per_fault_type"]).T, width="stretch")
        st.info("Injected-fault performance does not establish field sensor-failure performance. Statistical weather extremes are not independently verified disaster events.")
        st.json(measured["unmodified_unusual_weather"], expanded=False)
        with st.expander("Global XGBoost feature importance"):
            importance = pd.Series(metadata["feature_importance"]).head(12).sort_values()
            fig = go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h", marker_color="#58b1ff"))
            fig.update_layout(height=360, xaxis_title="Normalized gain importance")
            st.plotly_chart(fig, width="stretch")
            st.caption("Global model importance; it does not assign a causal explanation to an individual reading.")
with history:
    st.subheader("Recent anomaly history")
    st.caption("Current loaded window only, up to 72 observations. Resetting or changing location replaces this view.")
    if results is not None:
        records = results.tail(72)
        records = records[records.decision != NORMAL].drop(columns="evidence")
        st.dataframe(records, hide_index=True, width="stretch")
        st.download_button("Download anomaly history CSV", records.to_csv(index=False), "skyguard_anomaly_history.csv", "text/csv")
    else:
        st.info("Run detection to generate the anomaly history.")
st.markdown('<div class="footer"><span>SkyGuard AI · Data from Open-Meteo / Copernicus ERA5</span><span>Supports operator review. Three variables cannot confirm an extreme weather event.</span></div>', unsafe_allow_html=True)
