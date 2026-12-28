"""The land that drains to a gauge, from the USGS Network Linked Data Index."""

from __future__ import annotations

import json
from pathlib import Path

from shapely.geometry import shape
from shapely.ops import unary_union

from .http import cached

API = "https://api.water.usgs.gov/nldi/linked-data/nwissite"


def outline(gauge: str, cache: Path):
    """Catchment polygon in longitude/latitude."""
    raw = cached(cache, f"{API}/USGS-{gauge}/basin", {"f": "json", "simplified": "true"}, timeout=90)
    parts = [shape(f["geometry"]).buffer(0) for f in json.loads(raw)["features"]]
    return unary_union(parts)
