import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

# Load the API key from the .env file
load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API_KEY")

LAT, LON = 31.5497, 74.3436  # Lahore


def fetch_ow_weather():
    # Current weather (one row, right now)
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": LAT, "lon": LON, "appid": API_KEY, "units": "metric"}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    d = r.json()

    row = {
        "time": pd.to_datetime(d["dt"], unit="s", utc=True)
                  .tz_convert("Asia/Karachi").tz_localize(None).floor("h"),
        "ow_temperature": d["main"]["temp"],
        "ow_humidity": d["main"]["humidity"],
        "ow_wind_speed": d["wind"]["speed"] * 3.6,  # m/s to km/h
        "ow_wind_direction": d["wind"].get("deg"),
        "ow_precipitation": d.get("rain", {}).get("1h", 0.0),
    }
    return pd.DataFrame([row])


def fetch_ow_air(past_days=3):
    # Air pollution history, hourly, for the last few days
    end = int(time.time())
    start = end - past_days * 24 * 3600
    url = "https://api.openweathermap.org/data/2.5/air_pollution/history"
    params = {"lat": LAT, "lon": LON, "start": start, "end": end,
              "appid": API_KEY}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()

    rows = []
    for item in r.json()["list"]:
        rows.append({
            "time": pd.to_datetime(item["dt"], unit="s", utc=True)
                      .tz_convert("Asia/Karachi").tz_localize(None),
            "ow_aqi_1to5": item["main"]["aqi"],
            "ow_pm2_5": item["components"]["pm2_5"],
            "ow_pm10": item["components"]["pm10"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(fetch_ow_weather())
    air = fetch_ow_air()
    print(air.head())
    print(air.shape)