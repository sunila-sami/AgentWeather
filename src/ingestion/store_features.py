import os
import hopsworks
from dotenv import load_dotenv

from fetch_data import fetch_weather, fetch_air_quality
from impute import impute
from features import make_features

# Load keys from the .env file
load_dotenv()


def get_feature_store():
    # Log in to Hopsworks and return the feature store
    project = hopsworks.login(
        project=os.getenv("HOPSWORKS_PROJECT"),
        host="eu-west.cloud.hopsworks.ai",
        port=443,
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
    )
    return project.get_feature_store()


def save_to_hopsworks(raw_df, features_df):
    fs = get_feature_store()

    # Feature group 1: raw observations
    raw_fg = fs.get_or_create_feature_group(
        name="weather_raw",
        version=2,
        primary_key=["time"],
        event_time="time",
        time_travel_format="HUDI",
        description="Hourly raw weather and air quality for Lahore",
    )
    raw_fg.insert(raw_df, write_options={"wait_for_job": False})

    # Feature group 2: engineered features
    feat_fg = fs.get_or_create_feature_group(
        name="weather_features",
        version=2,
        primary_key=["time"],
        event_time="time",
        time_travel_format="HUDI",
        description="Hourly engineered features for Lahore",
    )
    feat_fg.insert(features_df, write_options={"wait_for_job": False})

    print("Saved raw and features to Hopsworks")

if __name__ == "__main__":
    weather = fetch_weather()
    air = fetch_air_quality()
    df = weather.merge(air, on="time", how="outer")

    raw = impute(df)
    features = make_features(raw)

    fs = get_feature_store()
    feat_fg = fs.get_or_create_feature_group(
        name="weather_features",
        version=2,
        primary_key=["time"],
        event_time="time",
        time_travel_format="HUDI",
        description="Hourly engineered features for Lahore",
    )
    feat_fg.insert(features, write_options={"wait_for_job": False})
    print("Saved features to Hopsworks")