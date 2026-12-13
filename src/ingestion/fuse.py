import numpy as np
import pandas as pd

from fetch_data import fetch_weather, fetch_air_quality
from fetch_openweather import fetch_ow_weather, fetch_ow_air
from fetch_aqicn import fetch_aqicn


def safe_fetch(name, fn, status):
    # Call one source. If it fails, record why and carry on.
    try:
        df = fn()
        status[name] = "ok"
        return df
    except Exception as e:
        status[name] = f"failed: {str(e)[:120]}"
        return None


def fuse():
    status = {}

    weather = safe_fetch("open_meteo_weather", fetch_weather, status)
    air = safe_fetch("open_meteo_air", fetch_air_quality, status)
    ow_w = safe_fetch("openweather_weather", fetch_ow_weather, status)
    ow_a = safe_fetch("openweather_air", fetch_ow_air, status)
    aqicn = safe_fetch("aqicn", fetch_aqicn, status)

    # Open-Meteo is the backbone (history and UV). Without it we stop.
    if weather is None or air is None:
        raise RuntimeError(f"Open-Meteo failed, cannot continue: {status}")

    df = weather.merge(air, on="time", how="outer")
    df["time"] = pd.to_datetime(df["time"])

    # Other sources are kept as separate columns, joined on the hour
    for extra in (ow_w, ow_a, aqicn):
        if extra is not None:
            extra = extra.copy()
            extra["time"] = pd.to_datetime(extra["time"])
            df = df.merge(extra, on="time", how="left")

    # Fused AQI: AQICN (real station) first, Open-Meteo as the fallback
    if "aqicn_aqi" not in df.columns:
        df["aqicn_aqi"] = np.nan
    aqicn_vals = pd.to_numeric(df["aqicn_aqi"], errors="coerce")
    df["aqi_fused"] = aqicn_vals.fillna(df["us_aqi"])
    df["aqi_source"] = np.where(aqicn_vals.notna(), "aqicn", "open_meteo")


    # Flag hours where the sources disagree a lot (data-quality signal)
    df["aqi_gap"] = (aqicn_vals - df["us_aqi"]).abs()
    df["sources_disagree"] = df["aqi_gap"] > 75

    return df, status


if __name__ == "__main__":
    df, status = fuse()
    print("Source status:")
    for k, v in status.items():
        print(f"  {k}: {v}")
    print("Shape:", df.shape)

    # Show the hours where AQICN has a value, next to Open-Meteo's AQI
    live = df[df["aqicn_aqi"].notna()]
    cols = [c for c in ["time", "us_aqi", "aqicn_aqi", "aqi_fused", "aqi_source",
                        "ow_aqi_1to5", "ow_pm2_5", "aqicn_station"] if c in df.columns]
    print(live[cols].to_string(index=False))