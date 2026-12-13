import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

METRICS = ["temperature_2m", "relative_humidity_2m", "us_aqi"]
N_TRAIN_HOURS = 24 * 30  # fit on the last 30 days of training (keeps it fast)


def scores(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


if __name__ == "__main__":
    raw = pd.read_parquet("data/raw_history.parquet")
    raw["time"] = pd.to_datetime(raw["time"])
    raw = raw.set_index("time").asfreq("h")

    # Same split time as train.py
    tr = pd.read_parquet("data/training.parquet").sort_values("time")
    cut = tr["time"].iloc[int(len(tr) * 0.8)]
    print("Validation starts:", cut)

    rows = []
    for col in METRICS:
        s = raw[col].astype(float)
        fit_data = s[s.index < cut].tail(N_TRAIN_HOURS)

        # Daily cycle (24 hours) handled by the seasonal part
        model = SARIMAX(fit_data, order=(1, 0, 1), seasonal_order=(1, 1, 0, 24))
        res = model.fit(disp=False, maxiter=50)

        y_all, p_all, naive_all = [], [], []
        origins = s[s.index >= cut].index[::24]  # one forecast per day
        for o in origins:
            target_hours = pd.date_range(o + pd.Timedelta(hours=1), periods=24, freq="h")
            if target_hours[-1] > s.index[-1]:
                break
            history = s[(s.index >= fit_data.index[0]) & (s.index <= o)]
            fc = res.apply(history).forecast(24)         # next 24 hours
            y_all += s.loc[target_hours].tolist()
            p_all += fc.tolist()
            naive_all += s.loc[target_hours - pd.Timedelta(hours=24)].tolist()

        rows.append({"metric": col, "model": "naive", **scores(y_all, naive_all)})
        rows.append({"metric": col, "model": "sarimax", **scores(y_all, p_all)})

    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    table.to_csv("data/model_scores_sarimax.csv", index=False)