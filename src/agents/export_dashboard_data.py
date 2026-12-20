import json
import os
import shutil

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

OUT = "dashboard/live"
KEEP = 500  # rows of history kept for each log
LOGS = {
    "agent_calls": ["agent", "model"],
    "drift_log": ["metric", "drift_type"],
    "agent_decisions": ["agent", "decision"],
}


def read_history(fs, name):
    # Older rows from the Feature Store (empty if the group is not ready yet)
    try:
        df = fs.get_feature_group(f"log_{name}", version=1).read()
        return df.drop(columns=["log_id"], errors="ignore")
    except Exception as e:
        print(f"{name}: Feature Store read skipped ({str(e)[:80]})")
        return pd.DataFrame()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    # Latest run: forecast, alerts, report, drift
    if os.path.exists("data/latest_run.json"):
        shutil.copy("data/latest_run.json", f"{OUT}/latest_run.json")

    fs = None
    try:
        import hopsworks
        project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                                  host="eu-west.cloud.hopsworks.ai", port=443,
                                  api_key_value=os.getenv("HOPSWORKS_API_KEY"))
        fs = project.get_feature_store()
    except Exception as e:
        print("Hopsworks login failed, using this run's logs only:", str(e)[:100])

    for name, key_cols in LOGS.items():
        parts = []
        if fs is not None:
            parts.append(read_history(fs, name))
        path = f"data/logs/{name}.csv"
        if os.path.exists(path):
            parts.append(pd.read_csv(path))
        parts = [p for p in parts if not p.empty]
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        df["logged_at"] = pd.to_datetime(df["logged_at"], utc=True).dt.floor("s")
        df = df.drop_duplicates(subset=["logged_at"] + [c for c in key_cols if c in df.columns])
        df = df.sort_values("logged_at", ascending=False).head(KEEP)
        df.to_csv(f"{OUT}/{name}.csv", index=False)
        print(f"{name}: {len(df)} rows exported")