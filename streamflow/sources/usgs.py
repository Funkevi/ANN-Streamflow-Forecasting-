"""River flow from the USGS Water Data API.

This is the current API. The older waterservices.usgs.gov service that most tutorials
use is being retired.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from .http import cached, get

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
