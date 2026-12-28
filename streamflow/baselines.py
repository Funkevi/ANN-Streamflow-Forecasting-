"""The methods the forecaster has to beat, each fitted river by river on the same years.

    persistence   tomorrow is like today
    climatology   the median flow for this time of year
    regression    ridge regression on recent flow, recent weather and the coming weather
    original ANN  the first version of this project: 30 days of rain and flow, 12 sigmoid units
    original LSTM the first version of this project: the same inputs, 12 LSTM units

The two originals keep their architecture, scaling, learning rates, batch size and loss.
They are extended from one day ahead to seven by giving the output layer seven units. They
get 100 passes over 29 years of data, which is 1.8 times as many weight updates as the
original's 200 passes over 8 years.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .dataset import Dataset
from .model import HORIZON

LAGS = 30


def persistence(data: Dataset, river: np.ndarray, day: np.ndarray) -> np.ndarray:
    return np.repeat(latest(data)[river, day][:, None], HORIZON, axis=1)


def latest(data: Dataset) -> np.ndarray:
    """Most recent observed flow on every day (carried forward over gaps)."""
    known = np.isfinite(data.flow)
    start = known.argmax(axis=1)[:, None]  # days before the first reading get that reading
    index = np.maximum.accumulate(np.where(known, np.arange(known.shape[1]), 0), axis=1)
    return np.take_along_axis(data.flow, np.maximum(index, start), axis=1)


def climatology(data: Dataset, half_window: int = 10) -> np.ndarray:
    """(river, 367) median training flow within ten days of each day of the year."""
    span = data.span("train")
    when, flow = data.days[span].day_of_year.to_numpy(), data.flow[:, span]
    table = np.full((len(flow), 367), np.nan)
    for day in range(1, 367):
        gap = np.abs(when - day)
        near = np.minimum(gap, 366 - gap) <= half_window
        table[:, day] = np.nanmedian(flow[:, near], axis=1)
    return table


class Regression:
    """Ridge regression in log space, one per river and lead time."""

    def __init__(self, data: Dataset, strength: float = 10.0):
        self.data, self.filled = data, filled_z(data)
        span = data.span("train")
        days = np.arange(span.start + LAGS, span.stop - HORIZON)
        self.weights = []
        for river in range(len(data.gauges)):
            x = self.design(np.full(len(days), river), days)
            y = data.z[river][days[:, None] + np.arange(1, HORIZON + 1)] - self.filled[river, days][:, None]
            good = np.isfinite(y).all(1)
            x, y = x[good], y[good]
            penalty = strength * np.eye(x.shape[1])
            penalty[0, 0] = 0
            self.weights.append(np.linalg.solve(x.T @ x + penalty, x.T @ y))

    def design(self, river: np.ndarray, day: np.ndarray, coming=None) -> np.ndarray:
        r = river[:, None]
        flow = self.filled[r, day[:, None] - np.arange(5)]
        recent = self.data.inputs[r, day[:, None] - np.arange(5)][..., [0, 2, 4]].reshape(len(day), -1)
        if coming is None:
            coming = self.data.inputs[r, day[:, None] + np.arange(1, HORIZON + 1)]
        coming = coming[..., [0, 1, 2, 4]]
        state = self.data.inputs[river, day][:, [3, 5, 6, 7, 8]]
        return np.c_[np.ones(len(day)), flow, recent, coming.reshape(len(day), -1), state]

    def predict(self, river: np.ndarray, day: np.ndarray, coming: np.ndarray | None = None) -> np.ndarray:
        """`coming` (n, 7, 9) replaces the measured weather of the week ahead with a forecast."""
        z = np.empty((len(day), HORIZON))
        for r in np.unique(river):
            mine = river == r
            z[mine] = self.design(river[mine], day[mine], None if coming is None else coming[mine]) @ self.weights[r]
        z += self.filled[river, day][:, None]
        offset, mean, spread = self.data.scale[river].T
        limit = np.nanmax(self.data.z[:, self.data.span("train")], axis=1)[river][:, None] + 1
        return np.maximum(np.exp(np.minimum(z, limit) * spread[:, None] + mean[:, None]) - offset[:, None], 0)


def filled_z(data: Dataset) -> np.ndarray:
    known = np.isfinite(data.z)
    index = np.maximum.accumulate(np.where(known, np.arange(known.shape[1]), 0), axis=1)
    return np.nan_to_num(np.take_along_axis(data.z, index, axis=1))


class OriginalANN(nn.Module):
    """One independent 60-12-7 sigmoid network per river, trained side by side."""

    def __init__(self, rivers: int, hidden: int = 12):
        super().__init__()
        limit1, limit2 = (6 / (2 * LAGS + hidden)) ** 0.5, (6 / (hidden + HORIZON)) ** 0.5
        self.w1 = nn.Parameter(torch.empty(rivers, 2 * LAGS, hidden).uniform_(-limit1, limit1))
        self.b1 = nn.Parameter(torch.zeros(rivers, 1, hidden))
        self.w2 = nn.Parameter(torch.empty(rivers, hidden, HORIZON).uniform_(-limit2, limit2))
        self.b2 = nn.Parameter(torch.zeros(rivers, 1, HORIZON))

    def forward(self, x):  # (river, batch, 30, 2)
        x = x.flatten(2)
        return torch.baddbmm(self.b2, torch.sigmoid(torch.baddbmm(self.b1, x, self.w1)), self.w2)


class OriginalLSTM(nn.Module):
    """One independent 12-unit LSTM per river, trained side by side."""

    def __init__(self, rivers: int, hidden: int = 12):
        super().__init__()
        self.hidden = hidden
        limit = (6 / (2 + 4 * hidden)) ** 0.5
        self.w = nn.Parameter(torch.empty(rivers, 2, 4 * hidden).uniform_(-limit, limit))
        square = torch.empty(rivers * 4, hidden, hidden)
        for block in square:
            nn.init.orthogonal_(block)
        self.u = nn.Parameter(square.reshape(rivers, 4, hidden, hidden).permute(0, 2, 1, 3)
                              .reshape(rivers, hidden, 4 * hidden))
        bias = torch.zeros(rivers, 1, 4 * hidden)
        bias[..., hidden:2 * hidden] = 1  # Keras starts the forget gate open
        self.b = nn.Parameter(bias)
        limit = (6 / (hidden + HORIZON)) ** 0.5
        self.w2 = nn.Parameter(torch.empty(rivers, hidden, HORIZON).uniform_(-limit, limit))
        self.b2 = nn.Parameter(torch.zeros(rivers, 1, HORIZON))

    def forward(self, x):
        h = c = x.new_zeros(x.shape[0], x.shape[1], self.hidden)
        for t in range(x.shape[2]):
            gates = torch.baddbmm(torch.baddbmm(self.b, x[:, :, t], self.w), h, self.u)
            i, f, new, o = gates.chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(new)
            h = torch.sigmoid(o) * torch.tanh(c)
        return torch.baddbmm(self.b2, h, self.w2)


class Original:
    """Trains either original network for every river and predicts in mm/day."""

    def __init__(self, data: Dataset, kind: str, epochs: int = 100, seed: int = 1, log=None):
        torch.manual_seed(seed)
        span = data.span("train")
        flow = latest(data)
        raw = np.stack([data.weather[..., 0], flow], -1)
        low, high = raw[:, span].min(1, keepdims=True), raw[:, span].max(1, keepdims=True)
        self.low, self.high = low[:, 0, 1], high[:, 0, 1]
        self.x = torch.from_numpy(((raw - low) / (high - low)).astype(np.float32))
        rivers = len(flow)
        days = torch.arange(span.start + LAGS, span.stop - HORIZON)
        self.net = OriginalANN(rivers) if kind == "ann" else OriginalLSTM(rivers)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=0.009 if kind == "ann" else 0.001, eps=1e-7)
        row, back, ahead = torch.arange(rivers)[:, None, None], torch.arange(-LAGS + 1, 1), torch.arange(1, HORIZON + 1)
        for epoch in range(epochs):
            shuffled = torch.rand(rivers, len(days)).argsort(1)
            for i in range(0, len(days) - 63, 64):
                day = days[shuffled[:, i:i + 64]][..., None]
                error = self.net(self.x[row, day + back]) - self.x[row, day + ahead, 1]
                optimiser.zero_grad()
                error.square().mean((1, 2)).sum().backward()  # rivers stay independent
                optimiser.step()
            if log:
                log(epoch, error.square().mean().item())

    @torch.no_grad()
    def predict(self, river: np.ndarray, day: np.ndarray) -> np.ndarray:
        """Expects the same issue days for every river, river by river."""
        rivers = len(self.low)
        days = torch.from_numpy(day.reshape(rivers, -1))
        parts = []
        for i in range(0, days.shape[1], 512):
            index = days[:, i:i + 512][..., None] + torch.arange(-LAGS + 1, 1)
            parts.append(self.net(self.x[torch.arange(rivers)[:, None, None], index]))
        scaled = torch.cat(parts, 1).numpy()
        span = (self.high - self.low)[:, None, None]
        return np.maximum(scaled * span + self.low[:, None, None], 0).reshape(-1, HORIZON)
