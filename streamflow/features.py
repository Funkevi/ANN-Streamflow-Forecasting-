"""Turn weather and flow into model inputs.

Used unchanged by training, evaluation and the live app; web/model.js repeats the
forward half (days after the last observation) and tests/test_app.py checks they agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SNOW_BELOW, RAIN_ABOVE = -1.0, 3.0  # degC: all snow below, all rain above, a mix between
MELT_RATE = 3.0  # mm of melt per degC above zero per day
WET_MEMORY = 200.0  # days: how long a wet season is remembered
WEATHER = ("liquid_log", "liquid", "melt", "snowpack", "temperature", "evaporation", "wetness",
           "season_sin", "season_cos")

# Catchment facts from CAMELS. Anything computed from river flow (runoff ratio, baseflow
# index, ...) is left out: it would leak the answer for rivers the model has not seen.
FACTS = ("area_gages2", "elev_mean", "slope_mean", "gauge_lat", "p_mean", "pet_mean", "aridity",
         "frac_snow", "p_seasonality", "high_prec_freq", "low_prec_freq", "soil_depth_statsgo",
         "soil_porosity", "soil_conductivity", "sand_frac", "clay_frac", "frac_forest", "lai_max",
         "geol_permeability", "carbonate_rocks_frac")
LOGGED = ("area_gages2", "slope_mean", "aridity", "soil_conductivity")


def evaporation(tmax: np.ndarray, tmin: np.ndarray, latitude, day_of_year: np.ndarray) -> np.ndarray:
    """Potential evaporation in mm/day (Hargreaves and Samani 1985)."""
    phi = np.radians(latitude)
    angle = 2 * np.pi * day_of_year / 365.0
    declination = 0.409 * np.sin(angle - 1.39)
    distance = 1 + 0.033 * np.cos(angle)
    sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(declination), -1, 1))
    radiation = 37.586 * distance * (sunset * np.sin(phi) * np.sin(declination)
                                     + np.cos(phi) * np.cos(declination) * np.sin(sunset))
    mean, spread = (tmax + tmin) / 2, np.sqrt(np.maximum(tmax - tmin, 0))
    return np.maximum(0.0023 * 0.408 * radiation * (mean + 17.8) * spread, 0)


def water(rain: np.ndarray, temperature: np.ndarray, pack=0.0, wet=None):
    """Split rain and snow, melt the snowpack, and keep a slow memory of wetness.

    Days run along the last axis. Returns (liquid, melt, snowpack, wetness), all in mm.
    Starting from any day's snowpack and wetness gives the same answer as running from
    the beginning.
    """
    share = np.clip((temperature - SNOW_BELOW) / (RAIN_ABOVE - SNOW_BELOW), 0, 1)
    liquid, snowfall = rain * share, rain * (1 - share)
    demand = MELT_RATE * np.maximum(temperature, 0)
    keep = np.exp(-1 / WET_MEMORY)
    melt, packs, wets = (np.empty(rain.shape) for _ in range(3))
    if wet is None:
        wet = rain[..., :365].mean(-1)
    for i in range(rain.shape[-1]):
        pack = pack + snowfall[..., i]
        melt[..., i] = np.minimum(pack, demand[..., i])
        pack = pack - melt[..., i]
        wet = keep * wet + (1 - keep) * (liquid[..., i] + melt[..., i])
        packs[..., i], wets[..., i] = pack, wet
    return liquid, melt, packs, wets


def weather_features(rain, tmax, tmin, day_of_year, latitude, pack=0.0, wet=None):
    """(..., days, 9) model inputs and (..., days, 2) states [snowpack, wetness]."""
    rain, tmax, tmin, day = (np.asarray(a, float) for a in (rain, tmax, tmin, day_of_year))
    temperature = (tmax + tmin) / 2
    liquid, melt, packs, wets = water(rain, temperature, pack, wet)
    season = 2 * np.pi * np.broadcast_to(day, rain.shape) / 365.25
    inputs = np.stack([
        np.log1p(liquid), liquid / 20, np.log1p(melt), np.log1p(packs) / 3, temperature / 12,
        evaporation(tmax, tmin, latitude, day) / 4, np.log1p(wets), np.sin(season), np.cos(season),
    ], axis=-1)
    return inputs.astype(np.float32), np.stack([packs, wets], axis=-1)


def flow_scale(flow_mm: np.ndarray) -> tuple[float, float, float]:
    """(offset, mean, spread) that map a river's flow to a standard range in log space."""
    known = flow_mm[np.isfinite(flow_mm)]
    offset = max(0.01 * float(known.mean()), 1e-4)
    logs = np.log(known + offset)
    return offset, float(logs.mean()), max(float(logs.std()), 0.1)


def to_z(flow_mm, scale):
    return (np.log(np.asarray(flow_mm) + scale[0]) - scale[1]) / scale[2]


def from_z(z, scale):
    return np.maximum(np.exp(np.asarray(z) * scale[2] + scale[1]) - scale[0], 0)


def facts_matrix(facts: pd.DataFrame, scales: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Raw static inputs per river: CAMELS facts plus how big and how variable its flow is."""
    table = facts.loc[:, list(FACTS)].astype(float).copy()
    table["area_gages2"] = areas
    for name in LOGGED:
        table[name] = np.log(np.maximum(table[name], 1e-3))
    return np.c_[table.to_numpy(), scales[:, 1], scales[:, 2]]
