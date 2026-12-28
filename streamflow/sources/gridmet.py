"""Daily weather over a catchment from gridMET (Abatzoglou 2013), 1979 to about two days ago.

The same source feeds training and the live app, so the model never meets weather
that was measured in a different way from what it learned on.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import contains_xy

from .http import SourceError, cached, get

SERVER = "http://thredds.northwestknowledge.net:8080/thredds/dodsC"
VARIABLES = {  # ours: (file, variable, scale, offset) -> mm, degC, degC
    "rain": ("pr", "precipitation_amount", 0.1, 0.0),
    "tmax": ("tmmx", "daily_maximum_temperature", 0.1, 220.0 - 273.15),
    "tmin": ("tmmn", "daily_minimum_temperature", 0.1, 210.0 - 273.15),
}
NORTH, WEST, STEP = 49.4, -124.7666666666, 1 / 24
ROWS, COLUMNS = 585, 1386
ORIGIN = pd.Timestamp("1979-01-01")
MISSING = 32767
MOST_CELLS_ACROSS = 4


@dataclass(frozen=True)
class Window:
    """A strided block of gridMET cells and the weight of each cell in the catchment mean."""

    row: tuple[int, int, int]
    column: tuple[int, int, int]
    weights: tuple[float, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return tuple((last - first) // step + 1 for first, step, last in (self.row, self.column))


def window(polygon) -> Window:
    west, south, east, north = polygon.bounds

    def axis(low: float, high: float, limit: int) -> tuple[int, int, int]:
        first, last = max(0, int(np.floor(low))), min(limit - 1, int(np.ceil(high)))
        step = max(1, int(np.ceil((last - first + 1) / MOST_CELLS_ACROSS)))
        first += ((last - first) % step) // 2  # centre the sample in the box
        return first, step, first + step * ((last - first) // step)

    row = axis((NORTH - north) / STEP, (NORTH - south) / STEP, ROWS)
    column = axis((west - WEST) / STEP, (east - WEST) / STEP, COLUMNS)
    lats = NORTH - STEP * np.arange(row[0], row[2] + 1, row[1])
    lons = WEST + STEP * np.arange(column[0], column[2] + 1, column[1])
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    inside = contains_xy(polygon, grid_lon, grid_lat).astype(float)
    if inside.sum() == 0:  # smaller than the grid spacing: nearest cell to the centre
        centre = polygon.centroid
        distance = (grid_lon - centre.x) ** 2 + (grid_lat - centre.y) ** 2
        inside.flat[int(distance.argmin())] = 1.0
    weights = inside / inside.sum()
    return Window(row, column, tuple(float(w) for w in weights.ravel()))


def days_available(file: str = "pr") -> int:
    text = get(f"{SERVER}/agg_met_{file}_1979_CurrentYear_CONUS.nc.dds", tries=5).text
    return int(re.search(r"day = (\d+)", text).group(1))


def decode(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """OPeNDAP binary -> (days, cells) of stored integers, NaN where missing."""
    marker = raw.find(b"\nData:\n")
    if marker < 0:
        raise SourceError("gridMET sent an error page instead of data")
    body = raw[marker + 7:]
    count = struct.unpack(">I", body[:4])[0]
    values = np.frombuffer(body, dtype=">u4", count=count, offset=8).astype(float)
    values[values >= MISSING] = np.nan
    return values.reshape(-1, shape[0] * shape[1])


def series(win: Window, name: str, first_day: int, last_day: int, cache: Path | None = None) -> pd.Series:
    """Catchment-mean daily series for one variable, by day number since 1979-01-01."""
    file, variable, scale, offset = VARIABLES[name]
    cut = "".join("[%d:%d:%d]" % part for part in ((first_day, 1, last_day), win.row, win.column))
    url = f"{SERVER}/agg_met_{file}_1979_CurrentYear_CONUS.nc.dods?{variable}.{variable}{cut}"
    raw = cached(cache, url, timeout=150, tries=6) if cache else get(url, timeout=60, tries=4).content
    try:
        cells = decode(raw, win.shape)
    except SourceError:
        if cache:
            cache.unlink(missing_ok=True)
        raise
    weights = np.where(np.isnan(cells), 0.0, np.array(win.weights))
    total = weights.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(total > 0, np.nansum(cells * weights, axis=1) / total, np.nan)
    days = ORIGIN + pd.to_timedelta(np.arange(first_day, first_day + len(mean)), unit="D")
    return pd.Series(mean * scale + offset, index=days, name=name)


def weather(win: Window, first_day: int, last_day: int, cache_stem: Path | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        name: series(win, name, first_day, last_day,
                     cache_stem.with_name(f"{cache_stem.name}_{name}.dods") if cache_stem else None)
        for name in VARIABLES
    })
