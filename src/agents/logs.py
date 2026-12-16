import os
import pandas as pd

LOG_DIR = "data/logs"


def log_rows(name, rows):
    # Append rows (a dict or a list of dicts) to data/logs/<name>.csv
    os.makedirs(LOG_DIR, exist_ok=True)
    if isinstance(rows, dict):
        rows = [rows]
    stamp = pd.Timestamp.now(tz="Asia/Karachi").isoformat()
    df = pd.DataFrame([{"logged_at": stamp, **r} for r in rows])
    path = f"{LOG_DIR}/{name}.csv"
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def log_decision(agent, decision, reason):
    # Every agent decision goes here
    log_rows("agent_decisions", {"agent": agent, "decision": decision, "reason": reason})