import json
import os

import altair as alt
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "live")
ASSETS = os.path.join(HERE, "assets")

st.set_page_config(page_title="AgentWeather Lahore", page_icon="🌤️", layout="wide")

# ---------- Colors ----------
AQI_BANDS = [(50, "Good", "#22C55E"), (100, "Moderate", "#EAB308"),
             (150, "Unhealthy for sensitive groups", "#F97316"),
             (200, "Unhealthy", "#EF4444"), (300, "Very unhealthy", "#9333EA"),
             (500, "Hazardous", "#7F1D1D")]

CSS = """
<style>
.banner {background: linear-gradient(120deg,#4F46E5,#7C3AED 45%,#EC4899);
  padding: 26px 32px; border-radius: 18px; color: white; margin-bottom: 18px;}
.banner h1 {margin: 0; font-size: 2.1rem; color: white;}
.banner p {margin: 6px 0 0 0; opacity: .92;}
.card {border-radius: 16px; padding: 16px 18px; color: white; min-height: 112px;
  box-shadow: 0 4px 14px rgba(0,0,0,.15);}
.card .lbl {font-size: .85rem; opacity: .92; letter-spacing: .03em;}
.card .val {font-size: 1.9rem; font-weight: 700; line-height: 1.25;}
.card .sub {font-size: .8rem; opacity: .9;}
.report {background: white; border-left: 8px solid #7C3AED; border-radius: 12px;
  padding: 18px 22px; box-shadow: 0 2px 10px rgba(0,0,0,.08);}
.alertbox {border-radius: 12px; padding: 12px 16px; color: white; margin-bottom: 10px;
  font-weight: 600;}
.chip {display:inline-block; padding: 3px 12px; border-radius: 999px; color: white;
  font-size: .85rem; font-weight: 600;}
h3 {color: #4F46E5;}

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def aqi_band(v):
    for limit, name, color in AQI_BANDS:
        if v <= limit:
            return name, color
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


def card(label, value, sub, c1, c2):
    return (f'<div class="card" style="background:linear-gradient(135deg,{c1},{c2})">'
            f'<div class="lbl">{label}</div><div class="val">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def chart(series, color, kind="area"):
    d = series.reset_index()
    d.columns = ["time", "value"]
    tip = [alt.Tooltip("time:T", format="%d %b %I:%M %p"), alt.Tooltip("value:Q", format=".2f")]
    base = alt.Chart(d).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%I %p")),
        y=alt.Y("value:Q", title=None), tooltip=tip)
    if kind == "bar":
        c = base.mark_bar(color=color, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    elif kind == "line":
        c = base.mark_line(color=color, strokeWidth=3, point=alt.OverlayMarkDef(color=color))
    else:
        c = base.mark_area(color=color, opacity=0.25) + base.mark_line(color=color, strokeWidth=3)
    st.altair_chart(c.properties(height=220), use_container_width=True)


def aqi_chart(series):
    d = series.reset_index()
    d.columns = ["time", "value"]
    d["level"] = d["value"].apply(lambda v: aqi_band(v)[0])
    c = alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%I %p")),
        y=alt.Y("value:Q", title=None),
        color=alt.Color("level:N", legend=alt.Legend(title="AQI level"),
                        scale=alt.Scale(domain=[b[1] for b in AQI_BANDS],
                                        range=[b[2] for b in AQI_BANDS])),
        tooltip=[alt.Tooltip("time:T", format="%d %b %I:%M %p"),
                 alt.Tooltip("value:Q", format=".0f"), "level:N"])
    st.altair_chart(c.properties(height=240), use_container_width=True)


def load_run():
    p = os.path.join(LIVE, "latest_run.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def load_csv(folder, name):
    p = os.path.join(folder, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


run = load_run()
if run is None:
    st.warning("No forecast has been published yet. Run the hourly workflow first.")
    st.stop()

age_h = (pd.Timestamp.now(tz="Asia/Karachi") - pd.Timestamp(run["generated_at"])).total_seconds() / 3600
st.markdown(
    f'<div class="banner"><h1>🌤️ AgentWeather: Lahore 24-hour forecast</h1>'
    f'<p>Weather and air-quality forecasts by a LangGraph agent team. '
    f'Last update: {run["generated_at"][:16].replace("T", " ")} ({age_h:.1f} hours ago)</p></div>',
    unsafe_allow_html=True)
if age_h > 3:
    st.error("This forecast is more than 3 hours old. The hourly pipeline may have stopped.")

f = pd.DataFrame(run["forecast"])
f["forecast_time"] = pd.to_datetime(f["forecast_time"])
f = f.set_index("forecast_time")

tab1, tab2, tab3, tab4 = st.tabs(["🌦️ Forecast", "🤖 Agent Activity",
                                  "📊 EDA and Explanations", "🚨 Drift and Failures"])

# ---------------- Forecast ----------------
with tab1:
    peak = float(f["aqi"].max())
    level, level_color = aqi_band(peak)
    cols = st.columns(6)
    cards = [
        ("AQI (peak)", f"{peak:.0f}", level, level_color, "#1E1B4B"),
        ("TEMPERATURE", f"{f['temperature_c'].min():.0f} to {f['temperature_c'].max():.0f} °C",
         "next 24 hours", "#F97316", "#EF4444"),
        ("RAIN CHANCE", f"{f['rain_probability'].max() * 100:.0f}%",
         f"{f['precipitation_mm'].sum():.1f} mm total", "#0EA5E9", "#2563EB"),
        ("HUMIDITY", f"{f['humidity_pct'].mean():.0f}%", "average", "#14B8A6", "#0F766E"),
        ("UV INDEX", f"{f['uv_index'].max():.1f}", "maximum", "#EAB308", "#CA8A04"),
        ("WIND", f"{f['wind_speed_kmh'].max():.0f} km/h", "maximum", "#8B5CF6", "#6D28D9"),
    ]
    for col, (label, value, sub, c1, c2) in zip(cols, cards):
        col.markdown(card(label, value, sub, c1, c2), unsafe_allow_html=True)

    st.markdown("### 📰 Weather report")
    st.markdown(f'<div class="report">{run["report"].replace(chr(10), "<br>")}</div>',
                unsafe_allow_html=True)
    st.caption(f"Written by: {run['report_source']}")

    st.markdown("### Air quality")
    aqi_chart(f["aqi"])
    a, b = st.columns(2)
    with a:
        st.markdown("### 🌡️ Temperature (°C)")
        chart(f["temperature_c"], "#F97316")
    with b:
        st.markdown("### 💧 Humidity (%)")
        chart(f["humidity_pct"], "#14B8A6")
    a, b = st.columns(2)
    with a:
        st.markdown("### 🌧️ Precipitation (mm)")
        chart(f["precipitation_mm"], "#0EA5E9", "bar")
    with b:
        st.markdown("### ☔ Rain probability (0 to 1)")
        chart(f["rain_probability"], "#2563EB")
    a, b = st.columns(2)
    with a:
        st.markdown("### ☀️ UV index")
        chart(f["uv_index"], "#EAB308")
    with b:
        st.markdown("### 💨 Wind speed (km/h)")
        chart(f["wind_speed_kmh"], "#8B5CF6")
    st.markdown("### 🧭 Wind direction (degrees)")
    chart(f["wind_direction_deg"], "#EC4899", "line")

# ---------------- Agent Activity ----------------
with tab2:
    st.markdown("### Active alerts")
    if run["alerts"]:
        for al in run["alerts"]:
            color = aqi_band(al["value"])[1] if al["metric"] == "AQI" else "#F97316"
            st.markdown(f'<div class="alertbox" style="background:{color}">'
                        f'{al["metric"]}: {al["level"]} (peak {al["value"]} {al["unit"]})</div>',
                        unsafe_allow_html=True)
        st.text(run["alert_text"])
        st.caption(f"Alert text written by: {run['alert_source']}")
    else:
        st.success("No hazards expected in the next 24 hours.")

    st.markdown("### Recent agent decisions")
    d = load_csv(LIVE, "agent_decisions.csv")
    if d.empty:
        st.info("No decisions logged yet.")
    else:
        st.dataframe(d.head(40), use_container_width=True, hide_index=True)

# ---------------- EDA and explanations ----------------
with tab3:
    st.markdown("### Exploratory data analysis")
    for fn, cap in [("eda_trend.png", "Daily trend of each metric"),
                    ("eda_hourly.png", "Pattern through the day"),
                    ("eda_monthly.png", "Pattern by month"),
                    ("eda_correlation.png", "Correlation between metrics"),
                    ("eda_rain_wind.png", "Rain and wind direction")]:
        p = os.path.join(ASSETS, fn)
        if os.path.exists(p):
            st.image(p, caption=cap, use_container_width=True)

    st.markdown("### Model scores (validation)")
    for fn, title in [("model_scores.csv", "Naive, Ridge, Random Forest"),
                      ("model_scores_sarimax.csv", "SARIMAX"),
                      ("model_scores_lstm.csv", "LSTM")]:
        t = load_csv(ASSETS, fn)
        if not t.empty:
            st.markdown(f"**{title}**")
            st.dataframe(t, use_container_width=True, hide_index=True)

    st.markdown("### SHAP: which inputs matter most")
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
    st.markdown("### Latest drift check")
    st.write(f"Action taken: **{run['drift_action']}**")
    if run["drift_events"]:
        st.dataframe(pd.DataFrame(run["drift_events"]), use_container_width=True, hide_index=True)
    else:
        st.success("No drift in the latest run.")

    st.markdown("### Drift log")
    dl = load_csv(LIVE, "drift_log.csv")
    if dl.empty:
        st.info("No drift events logged yet.")
    else:
        st.dataframe(dl, use_container_width=True, hide_index=True)

    st.markdown("### LLM calls")
    calls = load_csv(LIVE, "agent_calls.csv")
    if calls.empty:
        st.info("No LLM calls logged yet.")
    else:
        failed = calls[calls["status"] == "failed"]
        c = st.columns(3)
        c[0].markdown(card("CALLS LOGGED", len(calls), "all LLM calls", "#4F46E5", "#7C3AED"),
                      unsafe_allow_html=True)
        c[1].markdown(card("FAILED CALLS", len(failed), "failure log",
                           "#EF4444" if len(failed) else "#22C55E",
                           "#B91C1C" if len(failed) else "#15803D"), unsafe_allow_html=True)
        c[2].markdown(card("AVG LATENCY", f"{calls['latency_s'].mean():.1f} s", "per call",
                           "#0EA5E9", "#2563EB"), unsafe_allow_html=True)
        st.markdown("**Failed agent calls (failure log)**")
        if failed.empty:
            st.success("No failed calls.")
        else:
            st.dataframe(failed[["logged_at", "agent", "model", "response", "latency_s"]],
                         use_container_width=True, hide_index=True)
# ---------------- Footer ----------------
st.markdown(
    """
    <div style="margin-top:40px; padding:22px 26px; border-radius:16px; color:white;
         background:linear-gradient(120deg,#1E3A8A,#2563EB 50%,#0EA5E9);
         text-align:center; box-shadow:0 4px 14px rgba(0,0,0,.15);">
      <div style="font-size:1.1rem; font-weight:700;">🌤️ AgentWeather: Lahore</div>
      <div style="font-size:.95rem; margin-top:4px; opacity:.95;">by <b>Sunila Sami</b></div>
      <div style="opacity:.92; margin-top:8px;">
        24-hour forecasts for AQI, temperature, rain, humidity, UV and wind,
        written and monitored by a LangGraph agent team.
      </div>
      <div style="margin-top:12px; font-size:.85rem; opacity:.9;">
        Data: Open-Meteo · OpenWeather · AQICN &nbsp;|&nbsp;
        Stack: Hopsworks · scikit-learn · LangGraph · Groq · GitHub Actions · Streamlit
      </div>
      <div style="margin-top:10px; font-size:.78rem; opacity:.8;">
        Forecasts are model estimates and not official warnings.
        Check local authorities for health advice.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)