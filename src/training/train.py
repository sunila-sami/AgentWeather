import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# target column -> the "now" column used by the naive baseline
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

# month and day make the model learn the season, which does not repeat
DROP_FEATURES = ["month", "day"]


def scores(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_data():
    df = pd.read_parquet("data/training.parquet")
    df = df.sort_values("time").reset_index(drop=True)
    cut = int(len(df) * 0.8)  # time-based split
    return df.iloc[:cut], df.iloc[cut:]


if __name__ == "__main__":
    train, valid = load_data()
    X_cols = [c for c in train.columns
              if c != "time" and not c.startswith("target_") and c not in DROP_FEATURES]
    print("Train rows:", len(train), "| Validation rows:", len(valid))

    results = []

    # Continuous metrics: predict the CHANGE, then add it back
    for target, now_col in TARGETS.items():
        y_valid = valid[target]
        now_train, now_valid = train[now_col], valid[now_col]
        delta_train = train[target] - now_train  # what the model learns

        results.append({"target": target, "model": "naive",
                        **scores(y_valid, now_valid)})

        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "random_forest": RandomForestRegressor(
                n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
        }
        for name, model in models.items():
            model.fit(train[X_cols], delta_train)
            pred = now_valid + model.predict(valid[X_cols])  # naive + correction
            if target in ("target_rain_mm", "target_uv"):
                pred = np.clip(pred, 0, None)  # cannot be negative
            results.append({"target": target, "model": name,
                            **scores(y_valid, pred)})

    # Rain probability: a classifier, scored with Brier and AUC
    y_tr, y_va = train["target_rain_flag"], valid["target_rain_flag"]
    naive_flag = (valid["precipitation"] > 0.1).astype(float)
    rows = [("naive", naive_flag.values)]
    if y_tr.nunique() == 2:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                     n_jobs=-1, random_state=42)
        clf.fit(train[X_cols], y_tr)
        rows.append(("random_forest", clf.predict_proba(valid[X_cols])[:, 1]))
    for name, prob in rows:
        auc = roc_auc_score(y_va, prob) if y_va.nunique() == 2 else float("nan")
        results.append({"target": "target_rain_flag", "model": name,
                        "RMSE": float(np.sqrt(mean_squared_error(y_va, prob))),
                        "MAE": float(mean_absolute_error(y_va, prob)),
                        "R2": float(r2_score(y_va, prob)),
                        "AUC": auc})

    table = pd.DataFrame(results).round(3)
    print(table.to_string(index=False))
    table.to_csv("data/model_scores.csv", index=False)