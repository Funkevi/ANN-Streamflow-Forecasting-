"""Pack the trained Keras models, the scaler and the river record into one small file.

The desktop app reads app/streamflow_data.npz, so it needs neither TensorFlow nor netCDF.
Run from this version's folder (original/):  python app/export_model.py
Needs: numpy, h5py, xarray, netCDF4, scikit-learn, joblib.
"""
from pathlib import Path

import h5py
import joblib
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
LSTM = "lstm/sequential/lstm/lstm_cell/"


def main() -> None:
    river = xr.open_dataset(ROOT / "data/processed/CAMELS.nc")
    scaler = joblib.load(ROOT / "models/scaler.pkl")
    lstm = h5py.File(ROOT / "models/lstm_model.h5")["model_weights"]
    ann = h5py.File(ROOT / "models/ann_model.h5")["model_weights"]
    rain = river["daymet_prcp"].values[0].astype("f8")
    flow = river["QObs"].values[0].astype("f8")

    # The notebook's test windows must be exactly what the app rebuilds from the raw record.
    scaled = np.c_[rain, flow] * scaler.scale_ + scaler.min_
    first = len(flow) - 731
    windows = np.stack([scaled[first + k:first + k + 30] for k in range(701)])
    saved = np.loadtxt(ROOT / "data/processed/X_test_features.csv", delimiter=",", skiprows=1)
    target = np.loadtxt(ROOT / "data/processed/y_test_target.csv", skiprows=1)
    assert np.allclose(windows.reshape(701, 60), saved, atol=1e-9)
    assert np.allclose(scaled[first + 30:, 1], target, atol=1e-9)

    out = Path(__file__).with_name("streamflow_data.npz")
    np.savez_compressed(
        out,
        start=str(river["time"].values[0])[:10], rain=rain, flow=flow,
        scale=scaler.scale_, offset=scaler.min_,
        lstm_w=lstm[LSTM + "kernel"][()], lstm_u=lstm[LSTM + "recurrent_kernel"][()],
        lstm_b=lstm[LSTM + "bias"][()],
        lstm_out_w=lstm["dense/sequential/dense/kernel"][()],
        lstm_out_b=lstm["dense/sequential/dense/bias"][()],
        ann_w1=ann["dense_1/sequential_1/dense_1/kernel"][()],
        ann_b1=ann["dense_1/sequential_1/dense_1/bias"][()],
        ann_w2=ann["dense_2/sequential_1/dense_2/kernel"][()],
        ann_b2=ann["dense_2/sequential_1/dense_2/bias"][()],
    )
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
