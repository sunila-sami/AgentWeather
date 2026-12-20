import os
import sys

import joblib
import numpy as np
import pandas as pd
from model_store import ensure_models  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src", "ingestion"))

from fetch_data import fetch_air_quality, fetch_weather  # noqa: E402
from features import make_features  # noqa: E402
from impute import impute  # noqa: E402
from logs import log_decision, log_rows  # noqa: E402

TARGETS = ["target_aqi", "target_temp", "target_rain_mm", "target_rain_flag",
           "target_humidity", "target_uv", "target_wind_speed",
           "target_wind_sin", "target_wind_cos"]


def run_forecast():
    # 1. Latest data -> features
    df = fetch_weather().merge(fetch_air_quality(), on="time", how="outer")
    feats = make_features(impute(df))

    # 2. Keep the last 24 real hours (not the hours still to come)
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")
    feats = feats[feats["time"] <= now].tail(24).reset_index(drop=True)

    # 3. Each row predicts 24h ahead, so 24 rows give the next 24 hours
    out = pd.DataFrame({"forecast_time": feats["time"] + pd.Timedelta(hours=24)})
    for t in TARGETS:
        entry = joblib.load(os.path.join(ROOT, "models", f"{t}.joblib"))
        X = feats[entry["x_cols"]]
        if entry["kind"] == "classifier":
            out[t] = entry["model"].predict_proba(X)[:, 1]
        else:
            p = feats[entry["now_col"]].values + entry["model"].predict(X)
            out[t] = np.clip(p, 0, None) if entry["clip"] else p

    # 4. Friendly metric names (wind direction from sin and cos)
    f = pd.DataFrame({
        "forecast_time": out["forecast_time"],
        "aqi": out["target_aqi"].clip(0, 500),
        "temperature_c": out["target_temp"],
        "precipitation_mm": out["target_rain_mm"],
        "rain_probability": out["target_rain_flag"].clip(0, 1),
        "humidity_pct": out["target_humidity"].clip(0, 100),
        "uv_index": out["target_uv"],
        "wind_speed_kmh": out["target_wind_speed"].clip(lower=0),
        "wind_direction_deg": np.degrees(np.arctan2(out["target_wind_sin"],
                                                    out["target_wind_cos"])) % 360,
    })

    # 5. Forecast Ledger: time, metric, forecast
    made_at = pd.Timestamp.now(tz="Asia/Karachi").isoformat()
    long = f.melt(id_vars="forecast_time", var_name="metric", value_name="forecast")
    long["forecast_time"] = long["forecast_time"].astype(str)
    long["made_at"] = made_at
    log_rows("forecast_ledger", long.to_dict("records"))
    log_decision("forecast", "forecast created",
                 f"{len(f)} hours, from {f['forecast_time'].min()} to {f['forecast_time'].max()}")
    return f