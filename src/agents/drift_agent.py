import os
import sys

import joblib
import numpy as np
import pandas as pd
import requests
from model_store import ensure_models  # noqa: E402
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src", "ingestion"))
sys.path.insert(0, os.path.join(ROOT, "src", "training"))
from backfill import TARGET_COLS, make_targets  # noqa: E402
from fetch_data import fetch_air_quality, fetch_weather  # noqa: E402
from features import make_features  # noqa: E402
from impute import impute  # noqa: E402
from load_data import load_training_data  # noqa: E402
from logs import log_decision, log_rows  # noqa: E402

DATA_FEATURES = ["us_aqi", "pm2_5", "temperature_2m",
                 "relative_humidity_2m", "wind_speed_10m", "uv_index"]
PSI_THRESHOLD = 0.25         # above this, the live data looks different from training
ERROR_RATIO_THRESHOLD = 1.5  # recent error more than 1.5x the usual validation error
MODEL_TARGETS = ["target_aqi", "target_temp", "target_rain_mm", "target_humidity",
                 "target_uv", "target_wind_speed", "target_wind_sin",
                 "target_wind_cos", "target_rain_flag"]


def psi(ref, cur, bins=10):
    # Population Stability Index: how different two distributions are
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def predict(entry, df):
    X = df[entry["x_cols"]]
    if entry["kind"] == "classifier":
        return entry["model"].predict_proba(X)[:, 1]
    p = df[entry["now_col"]].values + entry["model"].predict(X)
    return np.clip(p, 0, None) if entry["clip"] else p


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def recently_triggered():
    # Do not start training more than once every 24 hours
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if token and repo:
        r = requests.get(
            f"https://api.github.com/repos/{repo}/actions/workflows/daily_train.yml/runs",
            headers={"Authorization": f"Bearer {token}"}, params={"per_page": 1}, timeout=30)
        runs = r.json().get("workflow_runs", []) if r.ok else []
        if not runs:
            return False
        last = pd.Timestamp(runs[0]["created_at"])
        return (pd.Timestamp.now(tz="UTC") - last) < pd.Timedelta(hours=24)

    path = "data/logs/drift_log.csv"
    if not os.path.exists(path):
        return False
    d = pd.read_csv(path)
    d = d[d["action"].astype(str).str.startswith("retrain triggered")]
    if d.empty:
        return False
    last = pd.to_datetime(d["logged_at"]).max()
    return (pd.Timestamp.now(tz="Asia/Karachi") - last) < pd.Timedelta(hours=24)

def trigger_training():
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return "retrain requested (not sent: no GitHub token)"
    r = requests.post(
        f"https://api.github.com/repos/{repo}/actions/workflows/daily_train.yml/dispatches",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        json={"ref": "main"}, timeout=30)
    return "retrain triggered" if r.status_code == 204 else f"retrain failed: HTTP {r.status_code}"


def run_drift():
    ensure_models()
    train, _ = load_training_data()
    valid = train.iloc[int(len(train) * 0.8):]

    # Recent live data: last 10 days, with features and (where known) targets
    live = fetch_weather(past_days=10).merge(fetch_air_quality(past_days=10), on="time", how="outer")
    recent = make_targets(make_features(impute(live)))
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).floor("h")
    recent = recent[recent["time"] <= now]
    train["time"] = pd.to_datetime(train["time"])
    same_month = train[train["time"].dt.month == now.month]
    ref = same_month if len(same_month) >= 300 else train
    events, checked = [], []

    # 1. Data drift: live features vs training features
    for col in DATA_FEATURES:
        score = psi(ref[col].dropna().values, recent[col].dropna().values)
        checked.append(("data", col, score, PSI_THRESHOLD))

    # 2. Model drift: recent error vs usual validation error
    for t in MODEL_TARGETS:
        entry = joblib.load(os.path.join(ROOT, "models", f"{t}.joblib"))
        cols = entry["x_cols"] + [t]
        rec = recent.dropna(subset=cols)
        if len(rec) < 24:
            continue
        usual = rmse(valid[t], predict(entry, valid))
        now_err = rmse(rec[t], predict(entry, rec))
        checked.append(("model", t, now_err / max(usual, 1e-9), ERROR_RATIO_THRESHOLD))

    for dtype, metric, score, thr in checked:
        if score > thr:
            events.append({"metric": metric, "drift_type": dtype, "score": round(score, 3),
                           "threshold": thr})

    if not events:
        log_decision("drift", "no drift", f"{len(checked)} checks, all under their thresholds")
        return events, checked, "no action"

    if recently_triggered():
        action = "drift found, training already requested in the last 24 hours"
    else:
        action = trigger_training()
    for e in events:
        log_rows("drift_log", {**e, "action": action})
    log_decision("drift", f"{len(events)} drift event(s)", action)
    return events, checked, action