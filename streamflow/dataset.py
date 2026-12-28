"""Assemble the downloads into aligned arrays: one row per river, one column per day.

    python -m streamflow.dataset

Periods (US water years, 1 October to 30 September) never overlap:
    train       1981-10-01 .. 2010-09-30   the model learns here
    validation  2010-10-01 .. 2014-09-30   used to pick settings and stop training
    test        2014-10-01 .. 2024-09-30   looked at once, for the reported scores
    archived    2024-10-01 .. 2026-09-30   real forecasts exist: year one adapts, year two tests
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .download import FIRST_DAY, START, gauges, last_day
from .features import facts_matrix, flow_scale, to_z, weather_features
from .paths import CACHE, DATA
from .sources import basin, camels, gridmet, usgs

FILE = DATA / "dataset.npz"
PERIODS = {
    "train": ("1981-10-01", "2010-09-30"),
    "validation": ("2010-10-01", "2014-09-30"),
    "test": ("2014-10-01", "2024-09-30"),
    "adapt": ("2024-10-01", "2025-09-30"),
    "archive": ("2025-10-01", "2026-09-30"),
}


@dataclass
class Dataset:
    gauges: np.ndarray      # (river,) USGS numbers
    days: pd.DatetimeIndex  # (day,)
    weather: np.ndarray     # (river, day, 3) rain mm, tmax, tmin degC
    inputs: np.ndarray      # (river, day, 9) see features.WEATHER
    states: np.ndarray      # (river, day, 2) snowpack, wetness
    flow: np.ndarray        # (river, day) mm/day, NaN where missing
    z: np.ndarray           # (river, day) standardised log flow
    scale: np.ndarray       # (river, 3)
    area: np.ndarray        # (river,) km2
    facts: np.ndarray       # (river, 22) raw static inputs
    latitude: np.ndarray    # (river,)

    def span(self, period: str) -> slice:
        first, last = PERIODS[period]
        return slice(self.days.get_loc(first), self.days.get_loc(last) + 1)

    def cfs(self, river: int) -> float:
        return self.area[river] / usgs.CFS_TO_MM


def build() -> Dataset:
    table = gauges()
    day, _ = last_day()
    days = pd.date_range(START, periods=day - FIRST_DAY + 1, freq="D")
    facts = camels.attributes().loc[table.index]
    area = table["area_km2"].to_numpy(float)
    learn = (days >= PERIODS["train"][0]) & (days <= PERIODS["train"][1])
    rows = {k: [] for k in ("weather", "flow", "z", "scale")}
    for i, gauge in enumerate(table.index):
        win = gridmet.window(basin.outline(gauge, CACHE / "basin" / f"{gauge}.json"))
        weather = gridmet.weather(win, FIRST_DAY, day, CACHE / "weather" / gauge).reindex(days)
        gaps = int(weather.isna().any(axis=1).sum())
        if gaps > 30:
            raise ValueError(f"{gauge}: {gaps} days without weather")
        weather = weather.interpolate(limit_direction="both")
        flow = usgs.daily_flow(gauge, START, "", CACHE / "flow" / f"{gauge}.csv")["flow"]
        flow = flow.reindex(days).to_numpy() * usgs.CFS_TO_MM / area[i]
        scale = flow_scale(flow[learn])  # training years only
        for key, value in (("weather", weather.to_numpy(np.float32)), ("flow", flow.astype(np.float32)),
                           ("z", to_z(flow, scale).astype(np.float32)), ("scale", scale)):
            rows[key].append(value)
    stacked = {k: np.stack(v) for k, v in rows.items()}
    rain, tmax, tmin = np.moveaxis(stacked["weather"], -1, 0)
    inputs, states = weather_features(rain, tmax, tmin, days.day_of_year.to_numpy(),
                                      table["lat"].to_numpy()[:, None])
    stacked |= {"inputs": inputs, "states": states.astype(np.float32)}
    return Dataset(gauges=table.index.to_numpy(str), days=days, area=area, latitude=table["lat"].to_numpy(),
                   facts=facts_matrix(facts, stacked["scale"], area), **stacked)


def load() -> Dataset:
    with np.load(FILE) as saved:
        parts = {k: saved[k] for k in saved.files}
    parts["days"] = pd.DatetimeIndex(parts["days"])
    return Dataset(**parts)


def main() -> None:
    data = build()
    np.savez(FILE, **{k: (v.values if k == "days" else v) for k, v in vars(data).items()})
    print(f"{len(data.gauges)} rivers, {len(data.days)} days to {data.days[-1].date()}")
    for name in PERIODS:
        part = data.flow[:, data.span(name)]
        print(f"  {name:10s} {part.shape[1]:6d} days  {np.isfinite(part).mean():6.1%} with flow")


if __name__ == "__main__":
    main()
