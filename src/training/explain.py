import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

TARGETS = ["target_aqi", "target_temp", "target_rain_mm", "target_humidity",
           "target_uv", "target_wind_speed", "target_wind_sin",
           "target_wind_cos", "target_rain_flag"]

if __name__ == "__main__":
    df = pd.read_parquet("data/training.parquet").sort_values("time").reset_index(drop=True)
    valid = df.iloc[int(len(df) * 0.8):]
    sample = valid.sample(min(500, len(valid)), random_state=42)  # keeps it fast

    os.makedirs("data/shap", exist_ok=True)
    rows = []
    for t in TARGETS:
        entry = joblib.load(f"models/{t}.joblib")
        X = sample[entry["x_cols"]]
        model = entry["model"]

        if entry["name"] == "ridge":
            # Ridge is a pipeline (scaler + linear model): explain the linear part
            scaler, lin = model.steps[0][1], model.steps[1][1]
            Xs = pd.DataFrame(scaler.transform(X), columns=X.columns)
            explainer = shap.LinearExplainer(lin, Xs)
            sv = explainer.shap_values(Xs)
            X_plot = Xs
        else:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X)
            if isinstance(sv, list):      # classifier: take the "rain" class
                sv = sv[1]
            elif getattr(sv, "ndim", 2) == 3:
                sv = sv[:, :, 1]
            X_plot = X

        plt.figure()
        shap.summary_plot(sv, X_plot, max_display=15, show=False)
        plt.title(f"{t} ({entry['name']})")
        plt.tight_layout()
        plt.savefig(f"data/shap/{t}.png", dpi=120)
        plt.close()

        # Top 5 features by average impact, for the report
        imp = pd.Series(np.abs(sv).mean(axis=0), index=X_plot.columns)
        for feat, val in imp.sort_values(ascending=False).head(5).items():
            rows.append({"target": t, "model": entry["name"],
                         "feature": feat, "mean_abs_shap": round(float(val), 4)})
        print("done:", t)

    pd.DataFrame(rows).to_csv("data/shap/top_features.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))