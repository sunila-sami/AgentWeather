import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

torch.manual_seed(42)
np.random.seed(42)

TARGETS = {
    "target_aqi": "us_aqi", "target_temp": "temperature_2m",
    "target_rain_mm": "precipitation", "target_humidity": "relative_humidity_2m",
    "target_uv": "uv_index", "target_wind_speed": "wind_speed_10m",
    "target_wind_sin": "wind_dir_sin", "target_wind_cos": "wind_dir_cos",
}
DROP = ["month", "day"]
SEQ = 24  # the model looks at the last 24 hours


class Net(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.lstm = nn.LSTM(n_in, 64, batch_first=True)
        self.out = nn.Linear(64, n_out)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])


def make_windows(X, Y, start):
    # one window of 24 rows for each row from `start` onwards
    xs = np.stack([X[i - SEQ + 1:i + 1] for i in range(start, len(X))])
    return torch.tensor(xs, dtype=torch.float32), Y[start:]


if __name__ == "__main__":
    df = pd.read_parquet("data/training.parquet").sort_values("time").reset_index(drop=True)
    cut = int(len(df) * 0.8)
    X_cols = [c for c in df.columns if c != "time" and not c.startswith("target_") and c not in DROP]
    t_names = list(TARGETS.keys())

    X = df[X_cols].values.astype(np.float32)
    now = np.stack([df[TARGETS[t]].values for t in t_names], axis=1)
    Y = np.stack([df[t].values for t in t_names], axis=1) - now  # predict the change

    # Scale using training rows only
    xm, xs = X[:cut].mean(0), X[:cut].std(0) + 1e-6
    ym, ys = Y[:cut].mean(0), Y[:cut].std(0) + 1e-6
    Xn = (X - xm) / xs
    Yn = ((Y - ym) / ys).astype(np.float32)

    Xtr, Ytr = make_windows(Xn[:cut], Yn[:cut], SEQ - 1)
    Xva, _ = make_windows(Xn, Yn, cut)  # windows may use the last train rows

    net = Net(len(X_cols), len(t_names))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    Ytr_t = torch.tensor(Ytr)

    for epoch in range(25):
        net.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[idx]), Ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}: train loss {total / len(perm):.4f}")

    net.eval()
    with torch.no_grad():
        pred_delta = net(Xva).numpy() * ys + ym
    pred = now[cut:] + pred_delta

    rows = []
    for j, t in enumerate(t_names):
        p = pred[:, j]
        if t in ("target_rain_mm", "target_uv"):
            p = np.clip(p, 0, None)
        y = df[t].values[cut:]
        rows.append({"target": t, "model": "lstm",
                     "RMSE": float(np.sqrt(mean_squared_error(y, p))),
                     "MAE": float(mean_absolute_error(y, p)),
                     "R2": float(r2_score(y, p))})
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    table.to_csv("data/model_scores_lstm.csv", index=False)