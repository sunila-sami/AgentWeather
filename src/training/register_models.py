import os
import shutil
import sys

import hopsworks
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

TARGETS = ["target_aqi", "target_temp", "target_rain_mm", "target_humidity",
           "target_uv", "target_wind_speed", "target_wind_sin",
           "target_wind_cos", "target_rain_flag"]


def get_project():
    return hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                           host="eu-west.cloud.hopsworks.ai", port=443,
                           api_key_value=os.getenv("HOPSWORKS_API_KEY"))


if __name__ == "__main__":
    upload_all = "--all" in sys.argv
    decisions = pd.read_csv("data/final_model_decisions.csv").set_index("target")
    mr = get_project().get_model_registry()

    for t in TARGETS:
        decision = str(decisions.loc[t, "decision"])
        if not upload_all and decision.startswith("kept"):
            print(f"{t}: unchanged, not uploaded")
            continue
        model = mr.python.create_model(
            name=t,
            metrics={"val_rmse": float(decisions.loc[t, "val_rmse"])},
            description=f"Best model for {t}. Decision: {decision}",
        )
        model.save(f"models/{t}.joblib", keep_original_files=True)
        print(f"{t}: uploaded to the Model Registry ({decision})")