"""Run the trained forecaster with NumPy alone, so the app does not need PyTorch.

models/forecaster.npz holds the ensemble. tests/ checks this file against PyTorch and
against web/model.js, which does the same sums in the browser.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .features import to_z
from .paths import MODEL, WEB

FILE = MODEL / "forecaster.npz"
LOOKBACK, HORIZON = 120, 7
QUANTILES = np.array([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
MIDDLE = 4


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _lstm(x, h, c, w):
    """x (batch, time, inputs). Returns all hidden states and the last (h, c)."""
    size, states = h.shape[1], []
    for t in range(x.shape[1]):
        gates = x[:, t] @ w["ih"].T + h @ w["hh"].T + w["b"]
        i, f, o = (_sigmoid(gates[:, k * size:(k + 1) * size]) for k in (0, 1, 3))
        c = f * c + i * np.tanh(gates[:, 2 * size:3 * size])
        h = o * np.tanh(c)
        states.append(h)
    return np.stack(states, 1), h, c


def _member(w: dict, past, future, facts, anchor):
    static = np.tanh((facts - w["facts_mean"]) / w["facts_std"] @ w["embed_w"].T + w["embed_b"])
    along = lambda n: np.repeat(static[:, None], n, axis=1)  # noqa: E731
    zero = np.zeros((len(past), w["enc_hh"].shape[1]), past.dtype)
    enc = {"ih": w["enc_ih"], "hh": w["enc_hh"], "b": w["enc_b"]}
    dec = {"ih": w["dec_ih"], "hh": w["dec_hh"], "b": w["dec_b"]}
    _, h, c = _lstm(np.concatenate([past, along(past.shape[1])], 2), zero, zero, enc)
    h, c = np.tanh(h @ w["bh_w"].T + w["bh_b"]), c @ w["bc_w"].T + w["bc_b"]
    lead_in = np.repeat(anchor[:, None, None], future.shape[1], axis=1)
    states, _, _ = _lstm(np.concatenate([future, lead_in, along(future.shape[1])], 2), h, c, dec)
    raw = np.maximum(states @ w["mix_w"].T + w["mix_b"], 0) @ w["out_w"].T + w["out_b"]
    middle = anchor[:, None] + raw[..., MIDDLE]
    gaps = np.logaddexp(0, raw)
    up = middle[..., None] + np.cumsum(gaps[..., MIDDLE + 1:], -1)
    down = middle[..., None] - np.cumsum(gaps[..., :MIDDLE][..., ::-1], -1)[..., ::-1]
    return np.concatenate([down, middle[..., None], up], -1)


class Ensemble:
    def __init__(self, file: Path = FILE):
        with np.load(file) as saved:
            arrays = {k: saved[k] for k in saved.files}
        self.stretch = arrays.pop("stretch")  # (7, 9) calibration factors, see calibrate.py
        self.members = [{k.split("/")[1]: v for k, v in arrays.items() if k.startswith(f"{i}/")}
                        for i in range(1 + max(int(k.split("/")[0]) for k in arrays))]

    def raw(self, past, future, facts, anchor) -> np.ndarray:
        """Average of the members' quantiles, before calibration."""
        inputs = [np.asarray(a, np.float32) for a in (past, future, facts, anchor)]
        return np.mean([_member(m, *inputs) for m in self.members], axis=0)

    def __call__(self, past, future, facts, anchor) -> np.ndarray:
        """(batch, 7 days, 9 quantiles) in standardised log flow."""
        return apply_stretch(self.raw(past, future, facts, anchor), self.stretch)


def apply_stretch(z: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """Widen or narrow each quantile's distance from the median."""
    middle = z[..., MIDDLE:MIDDLE + 1]
    return np.sort(middle + (z - middle) * stretch, axis=-1)


@lru_cache(1)
def ensemble() -> Ensemble:
    return Ensemble()


def past_inputs(inputs: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, float]:
    """Join weather inputs and flow for the last 120 days; returns (past, anchor)."""
    known = np.isfinite(z)
    filled = np.where(known, z, 0.0)
    anchor = float(z[np.flatnonzero(known)[-1]]) if known.any() else 0.0
    return np.c_[inputs, filled, known.astype(float)].astype(np.float32), anchor


def chance_above(z: np.ndarray, level) -> np.ndarray:
    """Probability that flow exceeds a level, from the quantiles (last axis).

    Between quantiles the odds are interpolated; beyond the 1% and 99% quantiles the
    tail fades exponentially at the rate set by the outermost pair.
    """
    z = np.asarray(z, float)
    level = np.broadcast_to(np.asarray(level, float), z.shape[:-1])
    levels = np.array(QUANTILES)
    k = np.clip((z < level[..., None]).sum(-1) - 1, 0, len(levels) - 2)
    low, high = (np.take_along_axis(z, at[..., None], -1)[..., 0] for at in (k, k + 1))
    inside = 1 - (levels[k] + (levels[k + 1] - levels[k]) * (level - low) / np.maximum(high - low, 1e-12))
    fade = np.log(5)
    above = 0.01 * np.exp(-np.maximum(level - z[..., -1], 0) / np.maximum(z[..., -1] - z[..., -2], 1e-6) * fade)
    below = 1 - 0.01 * np.exp(-np.maximum(z[..., 0] - level, 0) / np.maximum(z[..., 1] - z[..., 0], 1e-6) * fade)
    return np.where(level >= z[..., -1], above, np.where(level <= z[..., 0], below, inside))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def flood_daily(z: np.ndarray, river: dict, scale, cfs: float) -> np.ndarray:
    """Untuned chance, see overflow.py, that each day's peak passes the level: the average over the river's ratios."""
    levels = [float(to_z(river["level"] / ratio / cfs, scale)) for ratio in river["ratios"]]
    return np.mean([chance_above(z, level) for level in levels], axis=0)


def flood_tuned(raw: np.ndarray, tune: dict) -> tuple[np.ndarray, np.ndarray]:
    """(chance per day, chance at any time in the week). Raw chances have the seven days last."""
    squash = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    a, b = tune["day"]
    day = squash(a + b * logit(raw))
    a, b, c = tune["week"]
    week = squash(a + b * logit(raw.max(-1)) + c * logit(1 - np.prod(1 - raw, -1)))
    return day, np.maximum(week, day.max(-1))  # a week is never safer than its worst day


NAMES = {
    "embed.weight": "embed_w", "embed.bias": "embed_b", "bridge_h.weight": "bh_w", "bridge_h.bias": "bh_b",
    "bridge_c.weight": "bc_w", "bridge_c.bias": "bc_b", "mix.weight": "mix_w", "mix.bias": "mix_b",
    "out.weight": "out_w", "out.bias": "out_b", "facts_mean": "facts_mean", "facts_std": "facts_std",
    "encoder.weight_ih_l0": "enc_ih", "encoder.weight_hh_l0": "enc_hh",
    "decoder.weight_ih_l0": "dec_ih", "decoder.weight_hh_l0": "dec_hh",
}


def pack(models: list, stretch: np.ndarray, file: Path = FILE) -> None:
    """Save PyTorch members as plain arrays."""
    arrays = {"stretch": np.asarray(stretch, np.float32)}
    for i, model in enumerate(models):
        weights = {k: v.numpy() for k, v in model.state_dict().items()}
        for theirs, ours in NAMES.items():
            arrays[f"{i}/{ours}"] = weights[theirs]
        for part, short in (("encoder", "enc"), ("decoder", "dec")):
            arrays[f"{i}/{short}_b"] = weights[f"{part}.bias_ih_l0"] + weights[f"{part}.bias_hh_l0"]
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, **arrays)


def export_web(file: Path = FILE) -> None:
    """Write the same weights for the browser: one binary blob and a small index."""
    with np.load(file) as saved:
        index, blob, at = {}, [], 0
        for name in saved.files:
            values = saved[name].astype("<f4")
            index[name] = {"at": at, "shape": list(values.shape)}
            blob.append(values.tobytes())
            at += values.size
    folder = WEB / "model"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "weights.bin").write_bytes(b"".join(blob))
    (folder / "weights.json").write_text(json.dumps(index))
