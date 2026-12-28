"""Choose the rivers: active today, long record, spread over the whole country.

    python -m streamflow.select_gauges

Writes streamflow/gauges.csv. The choice uses record length, catchment size and position
only. No model result is looked at, so the selection cannot flatter the scores.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .paths import CACHE, ROOT
from .sources import camels, nws, usgs
from .sources.http import get

COUNT = 120
FIRST = "01013500"  # Fish River, Maine: the river of the original project
TABLE = ROOT / "streamflow" / "gauges.csv"


def record_spans(gauges: list[str]) -> pd.DataFrame:
    rows = []
    for i in range(0, len(gauges), 60):
        reply = get(f"{usgs.API}/time-series-metadata/items", {
            "f": "json", "parameter_code": "00060", "statistic_id": "00003", "limit": 1000,
            "skipGeometry": "true",
            "monitoring_location_id": ",".join(f"USGS-{g}" for g in gauges[i:i + 60]),
        }).json()
        for feature in reply["features"]:
            p = feature["properties"]
            rows.append((p["monitoring_location_id"][5:], p["begin"][:10], p["end"][:10],
                         p["primary"], p["state_name"], p["sublocation_identifier"]))
    return pd.DataFrame(rows, columns=["gauge", "begin", "end", "primary", "state", "sub"])


def spread(table: pd.DataFrame, count: int, first: str) -> list[str]:
    """Farthest-point sampling on the map, preferring gauges with NWS flood flows."""
    lat, lon = np.radians(table["lat"].to_numpy()), np.radians(table["lon"].to_numpy())
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    weight = np.where(table["flood"], 1.0, 0.55)
    chosen = [table.index.get_loc(first)]
    nearest = np.linalg.norm(xyz - xyz[chosen[0]], axis=1)
    while len(chosen) < count:
        pick = int(np.argmax(nearest * weight))
        chosen.append(pick)
        nearest = np.minimum(nearest, np.linalg.norm(xyz - xyz[pick], axis=1))
    return [table.index[i] for i in chosen]


def main() -> None:
    facts = camels.attributes()
    facts = facts[facts["area_gages2"].between(50, 12000)]
    spans = record_spans(list(facts.index))
    spans = spans[(spans["begin"] <= "1980-10-01") & (spans["end"] >= "2026-12-15")
                  & (spans["primary"] == "Primary")]
    spans = spans.drop_duplicates("gauge", keep=False).set_index("gauge")
    print(f"{len(facts)} catchments of a suitable size, {len(spans)} with a record from 1980 to now")

    with ThreadPoolExecutor(8) as pool:
        records = dict(zip(spans.index, pool.map(
            lambda g: nws.gauge(g, CACHE / "nws" / f"{g}.json"), spans.index)))
    table = pd.DataFrame({
        "name": facts["gauge_name"], "lat": facts["gauge_lat"], "lon": facts["gauge_lon"],
        "area_km2": facts["area_gages2"], "state": spans["state"],
    }).loc[spans.index]
    table["nws_id"] = [(records[g] or {}).get("lid", "") for g in table.index]
    table["flood"] = [len(nws.flood_flows(records[g])) > 0 for g in table.index]
    print(f"{int(table['flood'].sum())} of them have NWS flood flows")

    table = table.loc[spread(table, COUNT, FIRST)]
    table.index.name = "gauge"
    table.sort_index().to_csv(TABLE)
    print(f"wrote {len(table)} gauges in {table['state'].nunique()} states, "
          f"{int(table['flood'].sum())} with flood flows")


if __name__ == "__main__":
    main()
