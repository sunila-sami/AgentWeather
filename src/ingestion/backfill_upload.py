from datetime import date, timedelta

import pandas as pd

from backfill import (AIR_URL, AIR_VARS, MONTHS_BACK, TARGET_COLS,
                      WEATHER_URL, WEATHER_VARS, fetch_history, make_targets)
from features import make_features
from impute import impute
from store_features import get_feature_store

if __name__ == "__main__":
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=30 * MONTHS_BACK)

    # Download history, join, fill gaps, build features and targets
    weather = fetch_history(WEATHER_URL, WEATHER_VARS, start, end)
    air = fetch_history(AIR_URL, AIR_VARS, start, end)
    df = weather.merge(air, on="time", how="outer")
    raw = impute(df)
    feats = make_features(raw)
    full = make_targets(feats)

    # Training table = rows that have a target (same rule as backfill.py)
    training = full.iloc[:-24].dropna(subset=TARGET_COLS).dropna()
    print("Raw:", len(raw), "| Features:", len(feats), "| Training:", len(training))

    # Upload to Hopsworks
    fs = get_feature_store()

    raw_fg = fs.get_or_create_feature_group(
        name="weather_raw", version=2, primary_key=["time"], event_time="time",
        time_travel_format="HUDI",
        description="Hourly raw weather and air quality for Lahore")
    raw_fg.insert(raw, write_options={"wait_for_job": False})

    feat_fg = fs.get_or_create_feature_group(
        name="weather_features", version=2, primary_key=["time"], event_time="time",
        time_travel_format="HUDI",
        description="Hourly engineered features for Lahore")
    feat_fg.insert(feats, write_options={"wait_for_job": False})

    train_fg = fs.get_or_create_feature_group(
        name="weather_training", version=1, primary_key=["time"], event_time="time",
        time_travel_format="HUDI",
        description="Features plus 24h-ahead targets for training")
    train_fg.insert(training, write_options={"wait_for_job": False})

    print("Backfill uploaded to Hopsworks")