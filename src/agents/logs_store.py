import os

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

LOGS = {
    "forecast_ledger": "Every forecast: time, metric, forecast",
    "agent_calls": "Every LLM call: prompt, response, latency, status (failed calls = failure log)",
    "drift_log": "Every drift event: metric, type, score, threshold, action",
    "agent_decisions": "Every agent decision with its reason",
}


def sync_logs():
    import hopsworks
    project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                              host="eu-west.cloud.hopsworks.ai", port=443,
                              api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    fs = project.get_feature_store()

    for name, desc in LOGS.items():
        path = f"data/logs/{name}.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["logged_at"] = pd.to_datetime(df["logged_at"], utc=True)
        df["log_id"] = df["logged_at"].astype(str) + "_" + df.index.astype(str)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        fg = fs.get_or_create_feature_group(
            name=f"log_{name}", version=1, primary_key=["log_id"],
            event_time="logged_at", time_travel_format="HUDI", description=desc)
        fg.insert(df, write_options={"wait_for_job": False})
        print(f"log_{name}: {len(df)} rows sent to the Feature Store")