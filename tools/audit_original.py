"""How good was the first version, really? Compare it with the simplest possible forecasts.

    python tools/audit_original.py      (needs xarray, netCDF4, h5py, scikit-learn)

Uses the data, the split and the saved ANN weights in original/, untouched.
"""

from pathlib import Path

import h5py
import numpy as np
import xarray as xr
from sklearn.linear_model import LinearRegression

FOLDER = Path(__file__).resolve().parent.parent / "original"


def main() -> None:
    table = xr.open_dataset(FOLDER / "data/processed/CAMELS.nc")[["daymet_prcp", "QObs"]].isel(station_ids=0)
    values = table.to_dataframe()[["daymet_prcp", "QObs"]].dropna().to_numpy()
    split = int(len(values) * 0.8)
    low, high = values[:split].min(0), values[:split].max(0)
    scaled, flow = (values - low) / (high - low), values[split:, 1]
    truth = flow[30:]
    peak = truth >= np.percentile(truth, 90)

    def windows(rows, length):
        return np.array([rows[i:i + length].ravel() for i in range(len(rows) - length)])

    def show(name, predicted):
        error = (predicted - truth) ** 2
        print(f"{name:34s}{np.sqrt(error.mean()):9.1f}{np.sqrt(error[~peak].mean()):12.1f}{np.sqrt(error[peak].mean()):10.1f}")

    print(f"{len(truth)} test days, RMSE in ft3/s\n{'method':34s}{'all days':>9s}{'other days':>12s}{'peak days':>10s}")
    show("tomorrow = today", flow[29:-1])
    line = LinearRegression().fit(windows(scaled[:split], 5), scaled[5:split, 1])
    show("linear regression, 5 days", line.predict(windows(scaled[split:], 5)[25:]) * (high - low)[1] + low[1])
    with h5py.File(FOLDER / "models/ann_model.h5") as saved:
        layers = saved["model_weights"]
        w1, b1 = (layers[f"dense_1/sequential_1/dense_1/{k}"][()] for k in ("kernel", "bias"))
        w2, b2 = (layers[f"dense_2/sequential_1/dense_2/{k}"][()] for k in ("kernel", "bias"))
    hidden = 1 / (1 + np.exp(-(windows(scaled[split:], 30) @ w1 + b1)))
    show("original ANN (saved weights)", (hidden @ w2 + b2)[:, 0] * (high - low)[1] + low[1])
    print("original LSTM (notebook output)       263.5       139.7     715.8")


if __name__ == "__main__":
    main()
