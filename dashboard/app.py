import json
import os

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "live")
ASSETS = os.path.join(HERE, "assets")

st.set_page_config(page_title="AgentWeather Lahore", page_icon="🌤️", layout="wide")


def load_run():
    p = os.path.join(LIVE, "latest_run.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def load_csv(folder, name):
    p = os.path.join(folder, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def aqi_label(v):
    for limit, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                        (200, "Unhealthy"), (300, "Very unhealthy")]:
        if v <= limit:
            return name
    return "Hazardous"


run = load_run()
st.title("🌤️ AgentWeather: Lahore 24-hour forecast")
st.caption("Weather and air-quality forecasts written by a LangGraph agent team. "
           "Updated every hour by GitHub Actions.")

if run is None:
    st.warning("No forecast has been published yet. Run the hourly workflow first.")
    st.stop()

f = pd.DataFrame(run["forecast"])
f["forecast_time"] = pd.to_datetime(f["forecast_time"])
f = f.set_index("forecast_time")
st.caption(f"Last update: {run['generated_at']}")

tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Agent Activity", "EDA and Explanations",
                                  "Drift and Failures"])

# ---------------- Forecast ----------------
with tab1:
    st.subheader("Weather report")
    st.write(run["report"])
    st.caption(f"Written by: {run['report_source']}")

    c = st.columns(6)
    c[0].metric("AQI (peak)", round(f["aqi"].max()), aqi_label(f["aqi"].max()), delta_color="off")
    c[1].metric("Temperature", f"{f['temperature_c'].min():.0f} to {f['temperature_c'].max():.0f} C")
    c[2].metric("Rain chance", f"{f['rain_probability'].max() * 100:.0f}%")
    c[3].metric("Humidity (avg)", f"{f['humidity_pct'].mean():.0f}%")
    c[4].metric("UV (max)", f"{f['uv_index'].max():.1f}")
    c[5].metric("Wind (max)", f"{f['wind_speed_kmh'].max():.0f} km/h")

    a, b = st.columns(2)
    a.markdown("**AQI**")
    a.line_chart(f["aqi"])
    b.markdown("**Temperature (C)**")
    b.line_chart(f["temperature_c"])
    a, b = st.columns(2)
    a.markdown("**Precipitation (mm)**")
    a.bar_chart(f["precipitation_mm"])
    b.markdown("**Rain probability (0 to 1)**")
    b.line_chart(f["rain_probability"])
    a, b = st.columns(2)
    a.markdown("**Humidity (%)**")
    a.line_chart(f["humidity_pct"])
    b.markdown("**UV index**")
    b.line_chart(f["uv_index"])
    a, b = st.columns(2)
    a.markdown("**Wind speed (km/h)**")
    a.line_chart(f["wind_speed_kmh"])
    b.markdown("**Wind direction (degrees)**")
    b.line_chart(f["wind_direction_deg"])

# ---------------- Agent Activity ----------------
with tab2:
    st.subheader("Active alerts")
    if run["alerts"]:
        for al in run["alerts"]:
            st.warning(f"**{al['metric']}**: {al['level']} (peak {al['value']} {al['unit']})")
        st.text(run["alert_text"])
        st.caption(f"Alert text written by: {run['alert_source']}")
    else:
        st.success("No hazards expected in the next 24 hours.")

    st.subheader("Recent agent decisions")
    d = load_csv(LIVE, "agent_decisions.csv")
    if d.empty:
        st.info("No decisions logged yet.")
    else:
        st.dataframe(d.head(40), use_container_width=True, hide_index=True)

# ---------------- EDA and explanations ----------------
with tab3:
    st.subheader("Exploratory data analysis")
    eda = [("eda_trend.png", "Daily trend of each metric"),
           ("eda_hourly.png", "Pattern through the day"),
           ("eda_monthly.png", "Pattern by month"),
           ("eda_correlation.png", "Correlation between metrics"),
           ("eda_rain_wind.png", "Rain and wind direction")]
    for fn, cap in eda:
        p = os.path.join(ASSETS, fn)
        if os.path.exists(p):
            st.image(p, caption=cap, use_container_width=True)

    st.subheader("Model scores (validation)")
    for fn, title in [("model_scores.csv", "Naive, Ridge, Random Forest"),
                      ("model_scores_sarimax.csv", "SARIMAX"),
                      ("model_scores_lstm.csv", "LSTM")]:
        t = load_csv(ASSETS, fn)
        if not t.empty:
            st.markdown(f"**{title}**")
            st.dataframe(t, use_container_width=True, hide_index=True)

    st.subheader("SHAP: which inputs matter most")
    shap_dir = os.path.join(ASSETS, "shap")
    if os.path.isdir(shap_dir):
        names = sorted(x[:-4] for x in os.listdir(shap_dir) if x.endswith(".png"))
        if names:
            pick = st.selectbox("Target", names)
            st.image(os.path.join(shap_dir, pick + ".png"), use_container_width=True)
    top = load_csv(ASSETS, "top_features.csv")
    if not top.empty:
        st.markdown("**Top 5 features per target**")
        st.dataframe(top, use_container_width=True, hide_index=True)

# ---------------- Drift and failures ----------------
with tab4:
    st.subheader("Latest drift check")
    st.write(f"Action taken: **{run['drift_action']}**")
    if run["drift_events"]:
        st.dataframe(pd.DataFrame(run["drift_events"]), use_container_width=True, hide_index=True)
    else:
        st.success("No drift in the latest run.")

    st.subheader("Drift log")
    dl = load_csv(LIVE, "drift_log.csv")
    if dl.empty:
        st.info("No drift events logged yet.")
    else:
        st.dataframe(dl, use_container_width=True, hide_index=True)

    st.subheader("LLM calls")
    calls = load_csv(LIVE, "agent_calls.csv")
    if calls.empty:
        st.info("No LLM calls logged yet.")
    else:
        failed = calls[calls["status"] == "failed"]
        m = st.columns(3)
        m[0].metric("Calls logged", len(calls))
        m[1].metric("Failed calls", len(failed))
        m[2].metric("Average latency", f"{calls['latency_s'].mean():.1f} s")
        st.markdown("**Failed agent calls (failure log)**")
        if failed.empty:
            st.success("No failed calls.")
        else:
            st.dataframe(failed[["logged_at", "agent", "model", "response", "latency_s"]],
                         use_container_width=True, hide_index=True)