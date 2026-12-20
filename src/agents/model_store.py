import os
import shutil

from dotenv import load_dotenv

load_dotenv()

TARGETS = ["target_aqi", "target_temp", "target_rain_mm", "target_humidity",
           "target_uv", "target_wind_speed", "target_wind_sin",
           "target_wind_cos", "target_rain_flag"]


def ensure_models(folder="models"):
    # Download any missing model from the Hopsworks Model Registry
    missing = [t for t in TARGETS if not os.path.exists(f"{folder}/{t}.joblib")]
    if not missing:
        return
    import hopsworks
    project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                              host="eu-west.cloud.hopsworks.ai", port=443,
                              api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    mr = project.get_model_registry()
    os.makedirs(folder, exist_ok=True)
    for t in missing:
        latest = max(mr.get_models(t), key=lambda m: m.version)  # newest version
        src_dir = latest.download()
        shutil.copy(os.path.join(src_dir, f"{t}.joblib"), f"{folder}/{t}.joblib")
        print(f"{t}: downloaded version {latest.version} from the Model Registry")