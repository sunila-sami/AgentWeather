import html
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "live")
ASSETS = os.path.join(HERE, "assets")

st.set_page_config(page_title="AgentWeather Lahore", page_icon="🌤️", layout="wide")

# ---------- Weather thresholds ----------
AQI_BANDS = [
    (50, "Good", "#22C55E"),
    (100, "Moderate", "#EAB308"),
    (150, "Unhealthy for sensitive groups", "#F97316"),
    (200, "Unhealthy", "#EF4444"),
    (300, "Very unhealthy", "#A855F7"),
    (500, "Hazardous", "#991B1B"),
]

# ---------- Visual theme ----------
CSS = """
<style>
:root {
    --aw-bg: #071426;
    --aw-panel: #0d2038;
    --aw-panel-2: #102944;
    --aw-border: rgba(125, 190, 225, .19);
    --aw-text: #edf6ff;
    --aw-muted: #9bb2c9;
    --aw-cyan: #35d5f2;
}
.stApp {
    background:
      radial-gradient(ellipse at 12% 0%, rgba(22, 100, 160, .24), transparent 38%),
      radial-gradient(ellipse at 92% 12%, rgba(28, 73, 130, .22), transparent 34%),
      linear-gradient(145deg, #061222 0%, #091a30 48%, #071426 100%);
    color: var(--aw-text);
}
[data-testid="stHeader"] { background: rgba(5, 17, 32, .72); }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1500px; }
h1, h2, h3, h4, p, label, .stMarkdown { color: var(--aw-text); }
h2, h3 { letter-spacing: -.02em; }
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 8px; border-bottom: 1px solid var(--aw-border);
}
[data-testid="stTabs"] button[role="tab"] {
    color: #a9bfd4; background: rgba(13, 32, 56, .65);
    border: 1px solid transparent; border-radius: 10px 10px 0 0;
    padding: 11px 17px; font-weight: 650;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #f4fbff; background: linear-gradient(180deg, rgba(24, 83, 125, .62), rgba(13, 32, 56, .82));
    border: 1px solid rgba(53, 213, 242, .38); border-bottom: 2px solid var(--aw-cyan);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--aw-border); border-radius: 12px; overflow: hidden;
}
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stImage"] img { border-radius: 14px; }
div[data-testid="stSelectbox"] > label { color: var(--aw-muted); }
hr { border-color: var(--aw-border); }

.aw-banner {
    position: relative; overflow: hidden; isolation: isolate;
    padding: 28px 32px; border-radius: 22px; margin: 0 0 22px;
    color: white; border: 1px solid rgba(115, 202, 238, .28);
    background:
      linear-gradient(105deg, rgba(5, 18, 35, .98) 0%, rgba(8, 38, 66, .91) 55%, rgba(10, 67, 94, .72) 100%),
      radial-gradient(circle at 82% 25%, rgba(52, 211, 235, .3), transparent 28%);
    box-shadow: 0 18px 48px rgba(0, 0, 0, .28);
}
.aw-banner:after {
    content: ""; position: absolute; z-index: -1; right: -55px; top: -115px;
    width: 390px; height: 300px; border-radius: 50%;
    border: 1px solid rgba(94, 218, 245, .15);
    box-shadow: 0 0 0 24px rgba(94,218,245,.025), 0 0 0 55px rgba(94,218,245,.02);
}
.aw-kicker { color: #65e4f7; font-size: .75rem; font-weight: 800; letter-spacing: .18em; }
.aw-banner h1 { color: #fff; margin: 8px 0 5px; font-size: clamp(1.65rem, 3vw, 2.55rem); font-weight: 800; letter-spacing: -.04em; }
.aw-banner p { color: #c4d8e9; margin: 0; font-size: .94rem; }
.aw-live {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px;
    border-radius: 99px; color: #ffd7d7; background: rgba(220, 38, 38, .17);
    border: 1px solid rgba(248, 113, 113, .45); font-size: .7rem;
    font-weight: 800; letter-spacing: .1em;
}
.aw-live-dot { width: 7px; height: 7px; background: #fb5757; border-radius: 50%; box-shadow: 0 0 10px #fb5757; }
.aw-update { color: #9bb7ce; font-size: .8rem; margin-top: 13px; }

.aw-metric {
    min-height: 138px; padding: 17px 17px 15px; border-radius: 17px;
    background: linear-gradient(145deg, rgba(18, 43, 69, .96), rgba(9, 27, 48, .94));
    border: 1px solid var(--metric-border, var(--aw-border));
    box-shadow: 0 9px 25px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.035);
    position: relative; overflow: hidden;
}
.aw-metric:after {
    content: ""; position: absolute; width: 100px; height: 100px; right: -35px; top: -42px;
    border-radius: 50%; background: var(--metric-glow, rgba(53,213,242,.12)); filter: blur(5px);
}
.aw-metric-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.aw-metric-label { color:#a9c0d5; font-size:.72rem; font-weight:800; letter-spacing:.1em; }
.aw-metric-icon { font-size:1.35rem; }
.aw-metric-value { color:#f4fbff; font-size:clamp(1.35rem, 2vw, 1.85rem); line-height:1.25; font-weight:800; margin-top:14px; letter-spacing:-.035em; }
.aw-metric-sub { color:#9bb2c9; font-size:.77rem; margin-top:5px; }

.aw-section-label {
    color:#59d8ef; font-size:.72rem; font-weight:850; letter-spacing:.16em;
    text-transform:uppercase; margin: 2px 0 9px;
}
.aw-report {
    position:relative; overflow:hidden; padding:25px 27px 20px; margin: 5px 0 9px;
    border-radius:20px; border:1px solid rgba(72, 175, 215, .28);
    background:
      linear-gradient(115deg, rgba(7, 22, 41, .98), rgba(11, 39, 64, .96) 62%, rgba(10, 51, 73, .88)),
      radial-gradient(circle at 90% 0%, rgba(45, 190, 220, .22), transparent 36%);
    box-shadow: 0 16px 38px rgba(0,0,0,.22);
}
.aw-report:after {
    content:"LAHORE"; position:absolute; right:18px; bottom:-19px; pointer-events:none;
    color:rgba(140, 207, 226, .045); font-size:clamp(3rem, 8vw, 6.5rem);
    font-weight:900; letter-spacing:.12em;
}
.aw-report-top { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:17px; }
.aw-report-tag { color:#75e7f7; font-size:.72rem; font-weight:850; letter-spacing:.16em; }
.aw-report-pill { padding:4px 9px; border-radius:99px; background:rgba(14,165,233,.13); border:1px solid rgba(56,189,248,.28); color:#a7eaff; font-size:.68rem; font-weight:750; }
.aw-report h2 { color:#fff; font-size:clamp(1.45rem, 2.5vw, 2.1rem); line-height:1.2; margin:0 0 16px; letter-spacing:-.035em; }
.aw-report-body { color:#d4e3ef; font-size:.97rem; line-height:1.8; position:relative; z-index:1; }
.aw-report-body p { color:#d4e3ef; margin:0 0 12px; }
.aw-report-body p:last-child { margin-bottom:0; }
.aw-report-footer { border-top:1px solid rgba(145,190,215,.17); margin-top:19px; padding-top:12px; color:#8faec5; font-size:.72rem; letter-spacing:.03em; }
.aw-chart-panel {
    background:linear-gradient(145deg, rgba(14,35,58,.93), rgba(8,25,44,.93));
    border:1px solid var(--aw-border); border-radius:16px; padding:13px 14px 8px;
    box-shadow:0 8px 24px rgba(0,0,0,.14); margin-bottom:12px;
}
.aw-footer {
    margin-top:38px; padding:23px 24px; border-radius:17px; text-align:center;
    color:#dcecf8; border:1px solid rgba(75,176,216,.22);
    background:linear-gradient(110deg, #091a30, #103657 55%, #0b2943);
    box-shadow:0 12px 30px rgba(0,0,0,.2);
}
.aw-footer-title { font-size:1.08rem; font-weight:800; color:#fff; }
.aw-footer-muted { color:#a9c3d7; font-size:.84rem; line-height:1.6; margin-top:6px; }
.aw-footer-small { color:#819eb5; font-size:.72rem; margin-top:11px; }
@media (max-width: 700px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .aw-banner { padding:22px 19px; border-radius:17px; }
    .aw-report { padding:20px 17px 17px; }
    .aw-metric { min-height:125px; padding:14px; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def aqi_band(v):
    for limit, name, color in AQI_BANDS:
        if v <= limit:
            return name, color
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


def metric_card(label, value, sub, icon, accent):
    return f"""
    <div class="aw-metric" style="--metric-border:{accent}66; --metric-glow:{accent}30">
      <div class="aw-metric-top">
        <div class="aw-metric-label">{html.escape(str(label))}</div>
        <div class="aw-metric-icon">{icon}</div>
      </div>
      <div class="aw-metric-value">{html.escape(str(value))}</div>
      <div class="aw-metric-sub">{html.escape(str(sub))}</div>
    </div>
    """


def chart(series, color, kind="area"):
    d = series.reset_index()
    d.columns = ["time", "value"]
    tip = [
        alt.Tooltip("time:T", format="%d %b %I:%M %p", title="Time"),
        alt.Tooltip("value:Q", format=".2f", title="Value"),
    ]
    base = alt.Chart(d).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%I %p", labelColor="#a9bfd4",
                                                   titleColor="#a9bfd4", grid=False, tickColor="#49627a")),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(labelColor="#a9bfd4",
                                                    titleColor="#a9bfd4", gridColor="#294158",
                                                    domain=False, tickColor="#49627a")),
        tooltip=tip,
    )
    if kind == "bar":
        c = base.mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    elif kind == "line":
        c = base.mark_line(color=color, strokeWidth=3, point=alt.OverlayMarkDef(color=color, size=42))
    else:
        c = base.mark_area(color=color, opacity=0.18) + base.mark_line(color=color, strokeWidth=3)
    styled = c.properties(height=220, background="transparent").configure_view(
        strokeOpacity=0
    ).configure_axis(
        labelFont="Arial", labelFontSize=11, titleFont="Arial", titleFontSize=11
    ).configure_legend(
        labelColor="#c6d8e8", titleColor="#c6d8e8"
    )
    st.markdown('<div class="aw-chart-panel">', unsafe_allow_html=True)
    st.altair_chart(styled, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def aqi_chart(series):
    d = series.reset_index()
    d.columns = ["time", "value"]
    d["level"] = d["value"].apply(lambda v: aqi_band(v)[0])
    c = alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%I %p", labelColor="#a9bfd4",
                                                   grid=False, tickColor="#49627a")),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(labelColor="#a9bfd4",
                                                    gridColor="#294158", domain=False)),
        color=alt.Color(
            "level:N", legend=alt.Legend(title="AQI level", orient="top",
                                         labelColor="#c6d8e8", titleColor="#c6d8e8"),
            scale=alt.Scale(domain=[b[1] for b in AQI_BANDS],
                            range=[b[2] for b in AQI_BANDS]),
        ),
        tooltip=[
            alt.Tooltip("time:T", format="%d %b %I:%M %p", title="Time"),
            alt.Tooltip("value:Q", format=".0f", title="AQI"),
            "level:N",
        ],
    ).properties(height=240, background="transparent").configure_view(
        strokeOpacity=0
    ).configure_axis(
        labelFont="Arial", labelFontSize=11
    )
    st.markdown('<div class="aw-chart-panel">', unsafe_allow_html=True)
    st.altair_chart(c, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def load_run():
    p = os.path.join(LIVE, "latest_run.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def load_csv(folder, name):
    p = os.path.join(folder, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def render_weather_report(report):
    """Present the current generated report safely; no report content is hardcoded."""
    raw = str(report or "").strip()
    paragraphs = [p.strip() for p in raw.split("\n") if p.strip()]
    headline = paragraphs[0] if paragraphs else "Lahore: 24-hour weather outlook"
    # If the generated report begins with a short title, promote it to the headline.
    if len(headline) > 115:
        headline = "Lahore weather outlook: key conditions for the next 24 hours"
        body_paragraphs = paragraphs
    else:
        body_paragraphs = paragraphs[1:] or paragraphs
    body = "".join(f"<p>{html.escape(p)}</p>" for p in body_paragraphs)
    # Emphasize the warning panel when the live generated report mentions hazardous air.
    warning_terms = ("hazardous", "very unhealthy", "unhealthy", "poor air quality")
    warning = any(term in raw.lower() for term in warning_terms)
    warning_html = (
        '<span class="aw-report-pill" style="color:#ffd0c7;border-color:#ef654d66;background:#ef444422">⚠ AIR QUALITY WATCH</span>'
        if warning else
        '<span class="aw-report-pill">24-HOUR OUTLOOK</span>'
    )
    st.markdown(
        f"""
        <div class="aw-report">
          <div class="aw-report-top">
            <span class="aw-report-tag">WEATHER NEWS / FORECAST REPORT</span>
            {warning_html}
          </div>
          <h2>{html.escape(headline)}</h2>
          <div class="aw-report-body">{body or "<p>Weather report is not available.</p>"}</div>
          <div class="aw-report-footer">AI-generated weather briefing | Powered by AgentWeather</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


run = load_run()
if run is None:
    st.warning("No forecast has been published yet. Run the hourly workflow first.")
    st.stop()

age_h = (
    pd.Timestamp.now(tz="Asia/Karachi") - pd.Timestamp(run["generated_at"])
).total_seconds() / 3600

st.markdown(
    f"""
    <div class="aw-banner">
      <div class="aw-kicker">LAHORE • 24-HOUR WEATHER DESK</div>
      <div style="margin-top:10px"><span class="aw-live"><span class="aw-live-dot"></span> LIVE WEATHER</span></div>
      <h1>🌤️ AgentWeather: Lahore 24-hour forecast</h1>
      <p>Weather and air-quality forecasts by a LangGraph agent team.</p>
      <div class="aw-update">LAST UPDATED&nbsp; · &nbsp;{html.escape(run["generated_at"][:16].replace("T", " "))} &nbsp;({age_h:.1f} hours ago)</div>
    </div>
    """,
    unsafe_allow_html=True,
)
if age_h > 3:
    st.error("This forecast is more than 3 hours old. The hourly pipeline may have stopped.")

f = pd.DataFrame(run["forecast"])
f["forecast_time"] = pd.to_datetime(f["forecast_time"])
f = f.set_index("forecast_time")

# Navigation is intentionally unchanged.
tab1, tab2, tab3, tab4 = st.tabs([
    "🌦️ Forecast",
    "🤖 Agent Activity",
    "📊 EDA and Explanations",
    "🚨 Drift and Failures",
])

# ---------------- Forecast ----------------
with tab1:
    peak = float(f["aqi"].max())
    level, level_color = aqi_band(peak)
    cols = st.columns(6)
    cards = [
        ("AQI (PEAK)", f"{peak:.0f}", level, "🌫️", level_color),
        ("TEMPERATURE", f"{f['temperature_c'].min():.0f} to {f['temperature_c'].max():.0f} °C", "next 24 hours", "🌡️", "#F97316"),
        ("RAIN CHANCE", f"{f['rain_probability'].max() * 100:.0f}%", f"{f['precipitation_mm'].sum():.1f} mm total", "🌧️", "#38BDF8"),
        ("HUMIDITY", f"{f['humidity_pct'].mean():.0f}%", "average", "💧", "#2DD4BF"),
        ("UV INDEX", f"{f['uv_index'].max():.1f}", "maximum", "☀️", "#FBBF24"),
        ("WIND", f"{f['wind_speed_kmh'].max():.0f} km/h", "maximum", "💨", "#A78BFA"),
    ]
    for col, (label, value, sub, icon, accent) in zip(cols, cards):
        with col:
            st.markdown(metric_card(label, value, sub, icon, accent), unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    render_weather_report(run.get("report", ""))

    st.markdown("### 🌫️ Air quality forecast")
    aqi_chart(f["aqi"])
    a, b = st.columns(2)
    with a:
        st.markdown("### 🌡️ Temperature (°C)")
        chart(f["temperature_c"], "#FB923C")
    with b:
        st.markdown("### 💧 Humidity (%)")
        chart(f["humidity_pct"], "#2DD4BF")
    a, b = st.columns(2)
    with a:
        st.markdown("### 🌧️ Precipitation (mm)")
        chart(f["precipitation_mm"], "#38BDF8", "bar")
    with b:
        st.markdown("### ☔ Rain probability (0 to 1)")
        chart(f["rain_probability"], "#60A5FA")
    a, b = st.columns(2)
    with a:
        st.markdown("### ☀️ UV index")
        chart(f["uv_index"], "#FBBF24")
    with b:
        st.markdown("### 💨 Wind speed (km/h)")
        chart(f["wind_speed_kmh"], "#A78BFA")
    st.markdown("### 🧭 Wind direction (degrees)")
    chart(f["wind_direction_deg"], "#F472B6", "line")

# ---------------- Agent Activity ----------------
with tab2:
    st.markdown("### Active alerts")
    if run["alerts"]:
        for al in run["alerts"]:
            color = aqi_band(al["value"])[1] if al["metric"] == "AQI" else "#F97316"
            st.markdown(
                f'<div class="aw-metric" style="min-height:0;margin-bottom:10px;'
                f'border-color:{color}88;border-left:4px solid {color};">'
                f'<div style="font-weight:800;color:#fff">{html.escape(str(al["metric"]))}: '
                f'{html.escape(str(al["level"]))}</div>'
                f'<div style="color:#b6cadd;margin-top:4px">Peak {html.escape(str(al["value"]))} '
                f'{html.escape(str(al["unit"]))}</div></div>',
                unsafe_allow_html=True,
            )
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
    for fn, cap in [
        ("eda_trend.png", "Daily trend of each metric"),
        ("eda_hourly.png", "Pattern through the day"),
        ("eda_monthly.png", "Pattern by month"),
        ("eda_correlation.png", "Correlation between metrics"),
        ("eda_rain_wind.png", "Rain and wind direction"),
    ]:
        p = os.path.join(ASSETS, fn)
        if os.path.exists(p):
            st.image(p, caption=cap, use_container_width=True)

    st.markdown("### Model scores (validation)")
    for fn, title in [
        ("model_scores.csv", "Naive, Ridge, Random Forest"),
        ("model_scores_sarimax.csv", "SARIMAX"),
        ("model_scores_lstm.csv", "LSTM"),
    ]:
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
        c[0].markdown(metric_card("CALLS LOGGED", len(calls), "all LLM calls", "🧠", "#60A5FA"), unsafe_allow_html=True)
        c[1].markdown(metric_card("FAILED CALLS", len(failed), "failure log", "⚠️", "#EF4444" if len(failed) else "#22C55E"), unsafe_allow_html=True)
        c[2].markdown(metric_card("AVG LATENCY", f"{calls['latency_s'].mean():.1f} s", "per call", "⏱️", "#38BDF8"), unsafe_allow_html=True)
        st.markdown("**Failed agent calls (failure log)**")
        if failed.empty:
            st.success("No failed calls.")
        else:
            st.dataframe(
                failed[["logged_at", "agent", "model", "response", "latency_s"]],
                use_container_width=True,
                hide_index=True,
            )

# ---------------- Footer ----------------
st.markdown(
    """
    <div class="aw-footer">
      <div class="aw-footer-title">🌤️ AgentWeather: Lahore</div>
      <div class="aw-footer-muted">by <b>Sunila Sami</b></div>
      <div class="aw-footer-muted">
        24-hour forecasts for AQI, temperature, rain, humidity, UV and wind,
        written and monitored by a LangGraph agent team.
      </div>
      <div class="aw-footer-small">
        Data: Open-Meteo · OpenWeather · AQICN &nbsp;|&nbsp;
        Stack: Hopsworks · scikit-learn · LangGraph · Groq · GitHub Actions · Streamlit
      </div>
      <div class="aw-footer-small">
        Forecasts are model estimates and not official warnings.
        Check local authorities for health advice.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
