import os
import requests
import pandas as pd
from dotenv import load_dotenv

# Load the token from the .env file
load_dotenv()
TOKEN = os.getenv("AQICN_TOKEN")

# Lahore stations, by AQICN station ID (the number in the Cloud API link)
STATIONS = [
    "A576556",   # Punjab University, Lahore
  
]

MAX_AGE_HOURS = 6  # readings older than this are rejected


def fetch_station(station_id, now):
    # Return one reading, or None if the station is down or stale
    url = f"https://api.waqi.info/feed/{station_id}/"
    r = requests.get(url, params={"token": TOKEN}, timeout=30)
    r.raise_for_status()
    data = r.json()
    if data["status"] != "ok":
        print(f"Skipping {station_id}: {data.get('data')}")
        return None

    d = data["data"]
    name = d.get("city", {}).get("name", station_id)

    # Reject stale readings
    reading_iso = d.get("time", {}).get("iso")
    if not reading_iso:
        print(f"Skipping '{name}': no reading time")
        return None
    age_h = (now - pd.Timestamp(reading_iso)).total_seconds() / 3600
    if age_h > MAX_AGE_HOURS:
        print(f"Skipping '{name}': reading is {age_h:.0f} hours old")
        return None

    iaqi = d.get("iaqi", {})
    return {
        "aqi": d.get("aqi"),
        "pm2_5": iaqi.get("pm25", {}).get("v"),
        "pm10": iaqi.get("pm10", {}).get("v"),
        "station": name,
        "reading_time": reading_iso,
    }


def fetch_aqicn():
    now = pd.Timestamp.now(tz="Asia/Karachi")
    readings = []
    for sid in STATIONS:
        try:
            got = fetch_station(sid, now)
        except Exception as e:
            print(f"Skipping {sid}: {e}")
            got = None
        if got:
            readings.append(got)

    if not readings:
        raise ValueError("No fresh Lahore station found")

    df = pd.DataFrame(readings)
    # If more than one station is fresh, average them
    return pd.DataFrame([{
        "time": now.tz_localize(None).floor("h"),
        "aqicn_aqi": pd.to_numeric(df["aqi"], errors="coerce").mean(),
        "aqicn_pm2_5": pd.to_numeric(df["pm2_5"], errors="coerce").mean(),
        "aqicn_pm10": pd.to_numeric(df["pm10"], errors="coerce").mean(),
        "aqicn_station": " + ".join(df["station"]),
        "aqicn_reading_time": df["reading_time"].iloc[0],
    }])


if __name__ == "__main__":
    print(fetch_aqicn().T)