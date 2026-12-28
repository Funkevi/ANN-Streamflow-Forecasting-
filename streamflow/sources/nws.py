"""Flood stages and the official forecast from the National Weather Service (NWPS)."""

from __future__ import annotations

import json
from pathlib import Path

from .http import SourceError, cached, get

API = "https://api.water.noaa.gov/nwps/v1/gauges"
LEVELS = ("action", "minor", "moderate", "major")


def gauge(usgs_id: str, cache: Path | None = None) -> dict | None:
    """NWPS record for a USGS gauge, or None when the NWS does not list it."""
    url = f"{API}/{usgs_id}"
    try:
        raw = cached(cache, url, tries=3) if cache else get(url, tries=3).content
    except SourceError as error:
        if "HTTP 404" in str(error):
            return None
        raise
    return json.loads(raw)


def flood_flows(record: dict | None) -> dict[str, float]:
    """Flood category -> flow in ft3/s, keeping only categories the NWS gives a flow for."""
    if not record:
        return {}
    flood = record.get("flood") or {}
    unit = {"kcfs": 1000.0, "cfs": 1.0}.get((flood.get("flowUnits") or "cfs").lower())
    categories = flood.get("categories") or {}
    flows = {}
    for level in LEVELS:
        value = (categories.get(level) or {}).get("flow")
        if unit and isinstance(value, (int, float)) and value > 0:
            flows[level] = float(value) * unit
    # A threshold below a lower category is a data-entry problem at the source; drop the set.
    values = list(flows.values())
    return flows if values == sorted(values) else {}


def official_forecast(lid: str) -> list[dict]:
    """The NWS river forecast as [{time, flow}] in ft3/s; empty when none is issued."""
    try:
        reply = get(f"{API}/{lid}/stageflow/forecast", tries=2, timeout=30).json()
    except SourceError:
        return []
    scale = {"kcfs": 1000.0, "cfs": 1.0}
    for slot in ("primary", "secondary"):
        factor = scale.get((reply.get(f"{slot}Units") or "").lower())
        if factor:
            return [{"time": row["validTime"], "flow": row[slot] * factor}
                    for row in reply.get("data") or [] if (row.get(slot) or -1) >= 0]
    return []
