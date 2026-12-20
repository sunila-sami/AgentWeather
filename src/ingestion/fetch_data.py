import time

import pandas as pd
import requests

LAT, LON = 31.5497, 74.3436  # Lahore
TZ = "Asia/Karachi"


def get_json(url, params, tries=4, timeout=60):
    # Call an API. If it times out or fails, wait a little and try again.
    last_error = None
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_error = e
            wait = 5 * attempt  # 5, 10, 15 seconds
            print(f"  {url.split('/')[2]} failed (try {attempt}/{tries}): "
                  f"{str(e)[:80]}. Waiting {wait}s")
            if attempt < tries:
                time.sleep(wait)
    raise last_error


def fetch_weather(past_days=3):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
                  "uv_index,wind_speed_10m,wind_direction_10m",
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": TZ,
    }
    return pd.DataFrame(get_json(url, params)["hourly"])


def fetch_air_quality(past_days=3):
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": "us_aqi,pm2_5,pm10",
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": TZ,
    }
    return pd.DataFrame(get_json(url, params)["hourly"])


if __name__ == "__main__":
    weather = fetch_weather()
    air = fetch_air_quality()
    df = weather.merge(air, on="time", how="outer")
    print(df.head())
    print(df.shape)
    print(df.isna().sum())