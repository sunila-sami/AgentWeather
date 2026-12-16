import os

import hopsworks
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def load_training_data():
    # Read the training table from the Hopsworks Feature Store.
    # If that fails, fall back to the local parquet file.
    try:
        project = hopsworks.login(
            project=os.getenv("HOPSWORKS_PROJECT"),
            host="eu-west.cloud.hopsworks.ai",
            port=443,
            api_key_value=os.getenv("HOPSWORKS_API_KEY"),
        )
        fs = project.get_feature_store()
        df = fs.get_feature_group("weather_training", version=1).read()
        if len(df) == 0:
            raise RuntimeError("feature group is still empty")
        source = "hopsworks"
    except Exception as e:
        print("Feature Store read failed, using local file:", str(e)[:150])
        df = pd.read_parquet("data/training.parquet")
        source = "local"

    # Make time a plain Pakistan-time timestamp, same as the local data
    t = pd.to_datetime(df["time"])
    if t.dt.tz is not None:
        t = t.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    df["time"] = t
    df = df.sort_values("time").reset_index(drop=True)
    return df, source


if __name__ == "__main__":
    df, source = load_training_data()
    print("Source:", source)
    print("Rows:", len(df), "| Columns:", len(df.columns))
    print("Time range:", df["time"].min(), "to", df["time"].max())