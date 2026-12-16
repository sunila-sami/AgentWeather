import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from load_data import load_training_data

# target column -> the "now" column (the model learns the change from it)
TARGETS = {
    "target_aqi": "us_aqi",
    "target_temp": "temperature_2m",
    "target_rain_mm": "precipitation",
    "target_humidity": "relative_humidity_2m",
    "target_uv": "uv_index",
    "target_wind_speed": "wind_speed_10m",
    "target_wind_sin": "wind_dir_sin",
    "target_wind_cos": "wind_dir_cos",
}
DROP = ["month", "day"]
CLIP_AT_ZERO = ("target_rain_mm", "target_uv")


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def predict(entry, df):
    # Run a saved model on a table of features
    X = df[entry["x_cols"]]
    if entry["kind"] == "classifier":
        return entry["model"].predict_proba(X)[:, 1]
    p = df[entry["now_col"]].values + entry["model"].predict(X)
    return np.clip(p, 0, None) if entry["clip"] else p


def register(target, entry, new_score, valid, table):
    # Replace the saved model only if the new one is better on validation
    path = f"models/{target}.joblib"
    status = "saved (first model)"
    if os.path.exists(path):
        old = joblib.load(path)
        old_score = rmse(valid[target], predict(old, valid))  # same validation data
        if new_score < old_score:
            status = f"replaced (old {old_score:.3f} -> new {new_score:.3f})"
        else:
            status = f"kept old model (old {old_score:.3f} <= new {new_score:.3f})"
            entry = None
    if entry is not None:
        joblib.dump(entry, path)
    table.append({"target": target, "model": entry["name"] if entry else "-",
                  "val_rmse": round(new_score, 3), "decision": status})


if __name__ == "__main__":
    df, source = load_training_data()
    print("Training data source:", source)
    cut = int(len(df) * 0.8)  # time-based split
    train, valid = df.iloc[:cut], df.iloc[cut:]
    x_cols = [c for c in df.columns
              if c != "time" and not c.startswith("target_") and c not in DROP]

    os.makedirs("models", exist_ok=True)
    table = []

    # Continuous metrics: try Ridge and Random Forest, keep the better one
    for target, now_col in TARGETS.items():
        delta = train[target] - train[now_col]
        options = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "random_forest": RandomForestRegressor(
                n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
        }
        best = None
        for name, model in options.items():
            model.fit(train[x_cols], delta)
            entry = {"name": name, "model": model, "x_cols": x_cols, "kind": "regressor",
                     "now_col": now_col, "clip": target in CLIP_AT_ZERO}
            score = rmse(valid[target], predict(entry, valid))
            if best is None or score < best[1]:
                best = (entry, score)
        register(target, best[0], best[1], valid, table)

    # Rain probability: Random Forest classifier
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                 n_jobs=-1, random_state=42)
    clf.fit(train[x_cols], train["target_rain_flag"])
    entry = {"name": "random_forest", "model": clf, "x_cols": x_cols, "kind": "classifier"}
    score = rmse(valid["target_rain_flag"], predict(entry, valid))
    register("target_rain_flag", entry, score, valid, table)

    out = pd.DataFrame(table)
    print(out.to_string(index=False))
    out.to_csv("data/final_model_decisions.csv", index=False)