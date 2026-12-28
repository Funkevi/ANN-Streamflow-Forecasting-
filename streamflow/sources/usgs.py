"""River flow from the USGS Water Data API.

This is the current API. The older waterservices.usgs.gov service that most tutorials
use is being retired.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from .http import SourceError, cached, get

API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
CFS_TO_MM = 0.028316846592 * 86400 / 1000  # ft3/s over km2 -> mm/day


def daily_flow(gauge: str, start: str, end: str, cache: Path | None = None) -> pd.DataFrame:
    """Daily mean discharge in ft3/s, with `estimated` marking ice-affected or estimated days."""
    url = f"{API}/daily/items"
    params = {
        "f": "csv", "monitoring_location_id": f"USGS-{gauge}", "parameter_code": "00060",
        "statistic_id": "00003", "time": f"{start}/{end}", "limit": 50000, "skipGeometry": "true",
        "properties": "time,value,approval_status,qualifier",
    }
    raw = cached(cache, url, params, timeout=120) if cache else get(url, params, timeout=120).content
    return parse_daily(raw)


def parse_daily(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        return pd.DataFrame({"flow": pd.Series(dtype=float), "estimated": pd.Series(dtype=bool)},
                            index=pd.DatetimeIndex([], name="time"))
    table = pd.read_csv(io.BytesIO(raw), dtype={"qualifier": str, "approval_status": str})
    table["time"] = pd.to_datetime(table["time"])
    table["flow"] = pd.to_numeric(table["value"], errors="coerce")
    # Tidal or backwater gauges can report negative flow; the model works in log space.
    table.loc[table["flow"] < 0, "flow"] = np.nan
    table["estimated"] = table["qualifier"].fillna("").str.contains("ESTIMATED|ICE", case=False)
    table = table.sort_values("time").drop_duplicates("time", keep="last").set_index("time")
    return table[["flow", "estimated"]]


def annual_peaks(gauges: list[str], folder: Path) -> pd.DataFrame:
    """The highest moment of every water year (not a daily mean), in ft3/s, for many gauges."""
    parts = []
    for i in range(0, len(gauges), 40):
        raw = cached(folder / f"annual_{i}.csv", f"{API}/peaks/items", {
            "f": "csv", "parameter_code": "00060", "limit": 50000, "skipGeometry": "true",
            "monitoring_location_id": ",".join(f"USGS-{g}" for g in gauges[i:i + 40])}, timeout=120)
        parts.append(pd.read_csv(io.BytesIO(raw), dtype=str))
    table = pd.concat(parts)
    return pd.DataFrame({
        "gauge": table["monitoring_location_id"].str[5:], "day": pd.to_datetime(table["time"], errors="coerce"),
        "year": pd.to_numeric(table["water_year"], errors="coerce"), "peak": pd.to_numeric(table["value"], errors="coerce"),
        # Some old "peaks" are only the highest daily mean.
        "daily_only": table["qualifier"].fillna("").str.contains("MAXDAILYMEAN"),
    }).dropna(subset=["day", "year", "peak"]).reset_index(drop=True)


def highest_by_day(asks: list[tuple]) -> list[pd.Series]:
    """The highest reading of each day, for many (gauge, first day, last day, hours from UTC) at once."""
    def utc(day, zone):
        return (day - pd.Timedelta(hours=zone)).strftime("%Y-%m-%dT%H:%M:%SZ")

    limit = 50000
    query = {"op": "and", "args": [
        {"op": "=", "args": [{"property": "parameter_code"}, "00060"]},
        {"op": "or", "args": [{"op": "and", "args": [
            {"op": "=", "args": [{"property": "monitoring_location_id"}, f"USGS-{gauge}"]},
            {"op": ">=", "args": [{"property": "time"}, utc(first, zone)]},
            {"op": "<=", "args": [{"property": "time"}, utc(last + pd.Timedelta(days=1), zone)]}]}
            for gauge, first, last, zone in asks]}]}
    raw = get(f"{API}/continuous/items", {"f": "csv", "limit": limit, "skipGeometry": "true",
                                          "properties": "monitoring_location_id,time,value"}, timeout=120, query=query).content
    if not raw.strip():
        return [pd.Series(dtype=float) for _ in asks]
    table = pd.read_csv(io.BytesIO(raw), dtype={"monitoring_location_id": str})
    if len(table) >= limit:  # cut short: ask for half at a time
        if len(asks) == 1:
            raise SourceError(f"too many readings for {asks[0][0]}")
        half = len(asks) // 2
        return highest_by_day(asks[:half]) + highest_by_day(asks[half:])
    table["time"] = pd.to_datetime(table["time"], utc=True, format="ISO8601").dt.tz_localize(None)
    table["value"] = pd.to_numeric(table["value"], errors="coerce")
    by_gauge = {name[5:]: part for name, part in table.groupby("monitoring_location_id")}
    out = []
    for gauge, first, last, zone in asks:
        mine = by_gauge.get(gauge, table.iloc[:0])
        day = (mine["time"] + pd.Timedelta(hours=zone)).dt.normalize()
        mine, day = mine[day.between(first, last)], day[day.between(first, last)]
        count, top = mine.groupby(day)["value"].count(), mine.groupby(day)["value"].max()
        out.append(top[count >= 20])
    return out
