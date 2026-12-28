"""Runs the two trained networks with plain numpy and scores them on the test years."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

WINDOW = 30          # days of rain and flow each model is given
TEST_DAYS = 731      # last part of the record, never used for training

# Scores printed by Streamflow_Forecasting.ipynb. The self-test must reproduce them.
NOTEBOOK_RMSE = {
    "LSTM": {"all": 263.53, "normal": 139.74, "peak": 715.82},
    "ANN": {"all": 280.87, "normal": 112.01, "peak": 817.04},
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


class Forecaster:
    def __init__(self, path: Path | None = None) -> None:
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        with np.load(path or base / "streamflow_data.npz") as saved:
            self._d = {name: saved[name] for name in saved.files}
        self.start = date.fromisoformat(str(self._d["start"]))
        self.rain, self.flow = self._d["rain"], self._d["flow"]
        self._scaled = np.c_[self.rain, self.flow] * self._d["scale"] + self._d["offset"]
        self.first_target = len(self.flow) - TEST_DAYS + WINDOW
        self.targets = np.arange(self.first_target, len(self.flow))
        windows = np.stack([self._scaled[t - WINDOW:t] for t in self.targets])
        self.actual = self.flow[self.targets]
        self.predicted = {"LSTM": self._lstm(windows), "ANN": self._ann(windows)}
        self.peak_level = float(np.percentile(self.actual, 90))

    def _to_flow(self, scaled: np.ndarray) -> np.ndarray:
        return (scaled - self._d["offset"][1]) / self._d["scale"][1]

    def _lstm(self, x: np.ndarray) -> np.ndarray:
        d = self._d
        hidden = np.zeros((len(x), d["lstm_u"].shape[0]))
        cell = hidden.copy()
        for step in range(x.shape[1]):
            gates = x[:, step] @ d["lstm_w"] + hidden @ d["lstm_u"] + d["lstm_b"]
            keep_in, forget, new, out = np.split(gates, 4, axis=1)  # Keras gate order
            cell = _sigmoid(forget) * cell + _sigmoid(keep_in) * np.tanh(new)
            hidden = _sigmoid(out) * np.tanh(cell)
        return self._to_flow((hidden @ d["lstm_out_w"] + d["lstm_out_b"])[:, 0])

    def _ann(self, x: np.ndarray) -> np.ndarray:
        d = self._d
        hidden = _sigmoid(x.reshape(len(x), -1) @ d["ann_w1"] + d["ann_b1"])
        return self._to_flow((hidden @ d["ann_w2"] + d["ann_b2"])[:, 0])

    def day(self, index: int) -> date:
        """Calendar date of test day `index` (0 is the first forecast)."""
        return self.start + timedelta(days=int(self.targets[index]))

    def index_of(self, when: date) -> int:
        index = (when - self.start).days - self.first_target
        if not 0 <= index < len(self.targets):
            raise ValueError(f"pick a date from {self.day(0)} to {self.day(len(self.targets) - 1)}")
        return index

    def scores(self) -> dict[str, dict[str, float]]:
        """RMSE in ft³/s for all days, normal days and the top 10% (peak) days."""
        peak = self.actual >= self.peak_level
        series = dict(self.predicted)
        series["Same as yesterday"] = self.flow[self.targets - 1]
        return {
            name: {
                "all": rmse(p, self.actual),
                "normal": rmse(p[~peak], self.actual[~peak]),
                "peak": rmse(p[peak], self.actual[peak]),
            }
            for name, p in series.items()
        }

    def selftest(self) -> tuple[bool, str]:
        scores = self.scores()
        lines = [f"{len(self.actual)} forecasts, {self.day(0)} to {self.day(len(self.actual) - 1)}"]
        ok = len(self.actual) == 701
        for model, expected in NOTEBOOK_RMSE.items():
            for group, value in expected.items():
                match = abs(scores[model][group] - value) <= 0.01
                ok &= match
                lines.append(f"{'PASS' if match else 'FAIL'}  {model:<4} {group:<6} "
                             f"RMSE {scores[model][group]:7.2f}  notebook {value:7.2f}")
        lines.append("SELFTEST OK" if ok else "SELFTEST FAILED")
        return ok, "\n".join(lines)
