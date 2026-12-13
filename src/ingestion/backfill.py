import os
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from impute import impute
from features import make_features

LAT, LON = 31.5497, 74.3436  # Lahore
TZ = "Asia/Karachi"
MONTHS_BACK = 24

WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = ("temperature_2m,relative_humidity_2m,precipitation,"
                "uv_index,wind_speed_10m,wind_direction_10m")
AIR_VARS = "us_aqi,pm2_5,pm10"


def fetch_chunk(url, hourly, start, end):
    # Ask the API for one date range, retry up to 3 times if it fails
    params = {
        "latitude": LAT, "longitude": LON, "hourly": hourly,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "timezone": TZ,
    }
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return pd.DataFrame(r.json()["hourly"])
        except Exception as e:
            print(f"  retry {attempt + 1} after error: {e}")
            time.sleep(3)
    raise RuntimeError("API failed 3 times")


def fetch_history(url, hourly, start, end, days_per_chunk=30):
    # Download long history in small pieces (30 days each)
    frames = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=days_per_chunk - 1), end)
        print(f"Fetching {cur} to {chunk_end}")
        frames.append(fetch_chunk(url, hourly, cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return pd.concat(frames, ignore_index=True)


def make_targets(df):
    # Target = the value 24 hours in the future (shift by -24 rows)
    df = df.copy()
    df["target_aqi"] = df["us_aqi"].shift(-24)
    df["target_temp"] = df["temperature_2m"].shift(-24)
    df["target_rain_mm"] = df["precipitation"].shift(-24)
    df["target_humidity"] = df["relative_humidity_2m"].shift(-24)
    df["target_uv"] = df["uv_index"].shift(-24)
    df["target_wind_speed"] = df["wind_speed_10m"].shift(-24)

    # Rain yes/no label (1 if more than 0.1 mm), keep empty where unknown
    df["target_rain_flag"] = (df["target_rain_mm"] > 0.1).astype(float)
    df.loc[df["target_rain_mm"].isna(), "target_rain_flag"] = np.nan

    # Wind direction as sin and cos of the future angle
    future_angle = np.deg2rad(df["wind_direction_10m"].shift(-24))
    df["target_wind_sin"] = np.sin(future_angle)
    df["target_wind_cos"] = np.cos(future_angle)
    return df


TARGET_COLS = ["target_aqi", "target_temp", "target_rain_mm",
               "target_rain_flag", "target_humidity", "target_uv",
               "target_wind_speed", "target_wind_sin", "target_wind_cos"]

if __name__ == "__main__":
    end = date.today() - timedelta(days=1)       # up to yesterday
    start = end - timedelta(days=30 * MONTHS_BACK)

    # 1. Download history from both APIs
    weather = fetch_history(WEATHER_URL, WEATHER_VARS, start, end)
    air = fetch_history(AIR_URL, AIR_VARS, start, end)

    # 2. Join on time, fill gaps, build features, build targets
    df = weather.merge(air, on="time", how="outer")
    raw = impute(df)
    feats = make_features(raw)
    full = make_targets(feats)

    # 3. Split: rows with targets (training) and the newest 24 rows (forecasting only)
    forecast_only = full.tail(24)
    training = full.iloc[:-24].dropna(subset=TARGET_COLS)
    # first 24 rows have no lag_24h value, drop them too
    training = training.dropna()

    # 4. Save locally
    os.makedirs("data", exist_ok=True)
    raw.to_parquet("data/raw_history.parquet", index=False)
    training.to_parquet("data/training.parquet", index=False)
    forecast_only.to_parquet("data/forecast_only.parquet", index=False)

    print("Raw rows:", len(raw))
    print("Training rows:", len(training))
    print("Forecast-only rows:", len(forecast_only))
    print("Date range:", training["time"].min(), "to", training["time"].max())
    print(training[["time", "us_aqi", "target_aqi"]].head())