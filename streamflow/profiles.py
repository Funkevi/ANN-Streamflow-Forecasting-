"""Build the unchanging part of the app: river facts, normal flows, track records, replays, map.

    python -m streamflow.profiles

Writes web/data/. Run after training, evaluation and streamflow.overflow; the live forecast only reads it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from shapely.geometry import MultiPolygon

from . import infer
from .adapt import Archive, average
from .dataset import Dataset, load
from .download import gauges
from .evaluate import high_flow, members
from .features import from_z
from .model import HORIZON, QUANTILES
from .names import STATES, split_name
from .paths import CACHE, MODEL, RESULTS, WEB
from .sources import basin, gridmet, nws
from .sources.camels import attributes
from .train import Windows

OUT = WEB / "data"
USUAL = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
WEEKS = 53
REPLAY_BEFORE, REPLAY_AFTER = 12, 10


# ---- the map ------------------------------------------------------------------------------

def albers(lon, lat):
    """The projection of us-atlas 'albers' files (d3.geoAlbersUsa, lower 48 states)."""
    lon, lat = np.radians(np.asarray(lon, float) + 96), np.radians(np.asarray(lat, float))
    s0, s1 = np.sin(np.radians(29.5)), np.sin(np.radians(45.5))
    n = (s0 + s1) / 2
    c = 1 + s0 * (2 * n - s0)
    r0 = np.sqrt(c) / n

    def raw(x, y):
        r = np.sqrt(c - 2 * n * np.sin(y)) / n
        return r * np.sin(n * x), r0 - r * np.cos(n * x)

    cx, cy = raw(np.radians(-0.6), np.radians(38.7))
    x, y = raw(lon, lat)
    return 487.5 + 1300 * (x - cx), 305 - 1300 * (y - cy)


def state_shapes() -> list[dict]:
    """SVG paths of the lower 48 states from us-atlas (US Census Bureau, public domain)."""
    atlas = json.loads((CACHE / "us-atlas.json").read_text())
    (sx, sy), (tx, ty) = atlas["transform"]["scale"], atlas["transform"]["translate"]
    arcs = []
    for arc in atlas["arcs"]:
        points = np.cumsum(np.array(arc), axis=0) * (sx, sy) + (tx, ty)
        arcs.append(points)

    def ring(indexes):
        parts = [arcs[i] if i >= 0 else arcs[~i][::-1] for i in indexes]
        return np.concatenate([parts[0], *(p[1:] for p in parts[1:])])

    shapes = []
    for state in atlas["objects"]["states"]["geometries"]:
        name = state["properties"]["name"]
        if name not in STATES and name != "District of Columbia":
            continue
        polygons = state["arcs"] if state["type"] == "MultiPolygon" else [state["arcs"]]
        path = "".join("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in ring(r)) + "Z" for p in polygons for r in p)
        shapes.append({"name": name, "path": path})
    return shapes


def outline_path(gauge: str) -> str:
    shape = basin.outline(gauge, CACHE / "basin" / f"{gauge}.json")
    parts = shape.geoms if isinstance(shape, MultiPolygon) else [shape]
    out = []
    for part in parts:
        x, y = albers(*np.array(part.simplify(0.004).exterior.coords).T)
        out.append("M" + "L".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y)) + "Z")
    return "".join(out)


# ---- one river ----------------------------------------------------------------------------

def usual_flows(data: Dataset, river: int) -> list[list[float]]:
    """Normal range by week of the year, 1981 to 2010, in ft3/s."""
    span = data.span("train")
    when, flow = data.days[span].day_of_year.to_numpy(), data.flow[river, span] * data.cfs(river)
    table = []
    for week in range(WEEKS):
        gap = np.abs(when - (week * 7 + 4))
        near = np.minimum(gap, 366 - gap) <= 12
        table.append(np.nanquantile(flow[near], USUAL).round(2).tolist())
    return table


def replays(data: Dataset, river: int, archive_pick) -> list[dict]:
    """The three biggest floods of 2014 to 2024 and the biggest of 2026, forecast day by day."""
    flow = data.flow[river]
    found = []
    span = data.span("test")
    masked = np.full(len(flow), -np.inf)
    inner = slice(span.start + REPLAY_BEFORE + 1, span.stop - REPLAY_AFTER - HORIZON)
    masked[inner] = np.nan_to_num(flow[inner], nan=-np.inf)
    while len(found) < 3:
        peak = int(masked.argmax())
        masked[max(0, peak - 60):peak + 60] = -np.inf
        window = flow[peak - REPLAY_BEFORE - HORIZON:peak + REPLAY_AFTER + 1]
        if np.isfinite(window).all():
            found.append({"peak": peak, "weather": "measured"})
        if not np.isfinite(masked).any():
            break
    if archive_pick is not None:
        found.append({"peak": archive_pick, "weather": "forecast"})
    return found


def archive_peaks(data: Dataset, archive: Archive) -> dict[int, int]:
    out, span = {}, data.span("archive")
    for river in archive.rivers:
        flow = data.flow[river].copy()
        flow[:span.start + REPLAY_BEFORE + 1] = -np.inf
        flow[span.stop - REPLAY_AFTER - HORIZON:] = -np.inf
        peak = int(np.nanargmax(flow))
        if np.isfinite(data.flow[river, peak - REPLAY_BEFORE:peak + REPLAY_AFTER + 1]).all():
            out[int(river)] = peak
    return out


def fill_replays(data: Dataset, plans: dict[int, list[dict]], archive: Archive) -> None:
    """Run the model for every replay day in one go."""
    windows, before = Windows(data), members("member_*.pt")
    rows = [(r, p["peak"] + k, i) for r, ps in plans.items() for i, p in enumerate(ps)
            if p["weather"] == "measured" for k in range(-REPLAY_BEFORE, REPLAY_AFTER)]
    river, day = (torch.tensor([row[k] for row in rows]) for k in (0, 1))
    z = average(before, windows, river, day)
    after, model = members("adapted_*.pt"), infer.Ensemble()
    a_river, a_day, last, future = archive.samples("archive", np.arange(len(archive.rivers)))
    peaks = {(r, p["peak"] + k): i for r, ps in plans.items() for i, p in enumerate(ps)
             if p["weather"] == "forecast" for k in range(-REPLAY_BEFORE, REPLAY_AFTER)}
    keep = [j for j, key in enumerate(zip(a_river.tolist(), a_day.tolist())) if key in peaks]
    z2 = infer.apply_stretch(average(after, windows, a_river[keep], a_day[keep], last=last[keep], future=future[keep]),
                             model.stretch)
    rows += [(int(a_river[j]), int(a_day[j]), peaks[int(a_river[j]), int(a_day[j])]) for j in keep]
    for (r, d, i), q in zip(rows, np.concatenate([z, z2])):
        cfs = from_z(q, data.scale[r]) * data.cfs(r)
        plans[r][i].setdefault("runs", {})[d] = np.array([[float(f"{v:.4g}") for v in row] for row in cfs[:, [1, 3, 4, 5, 7]]]).tolist()


def main() -> None:
    data, table, facts = load(), gauges(), attributes()
    archive = Archive(data)
    level = high_flow(data)
    scores = pd.read_csv(RESULTS / "test_rivers.csv", dtype={"gauge": str}).set_index("gauge")
    peaks = archive_peaks(data, archive)
    overflow = json.loads((MODEL / "overflow.json").read_text())
    plans = {r: replays(data, r, peaks.get(r)) for r in range(len(table))}
    fill_replays(data, plans, archive)
    (OUT / "rivers").mkdir(parents=True, exist_ok=True)
    x, y = albers(table["lon"], table["lat"])
    listing = []
    for r, gauge in enumerate(table.index):
        row, fact = table.iloc[r], facts.loc[gauge]
        river, place = split_name(row["name"], row["state"])
        record = nws.gauge(gauge, CACHE / "nws" / f"{gauge}.json")
        flows = nws.flood_flows(record)
        to_cfs = data.cfs(r)
        listing.append({"id": gauge, "river": river, "place": place, "state": row["state"],
                        "x": round(float(x[r]), 1), "y": round(float(y[r]), 1), "nse3": float(scores.loc[gauge, "nse_forecaster_day3"])})
        events = []
        for plan in plans[r]:
            runs, peak = plan.pop("runs"), plan["peak"]
            first = peak - REPLAY_BEFORE - 14
            events.append({
                "peak_day": str(data.days[peak].date()), "weather": plan["weather"],
                "peak": round(float(data.flow[r, peak] * to_cfs), 1), "first": str(data.days[first].date()),
                "flow": [None if np.isnan(v) else float(f"{v * to_cfs:.4g}") for v in data.flow[r, first:peak + REPLAY_AFTER + HORIZON + 1]],
                "rain": np.round(data.weather[r, first:peak + REPLAY_AFTER + HORIZON + 1, 0], 1).tolist(),
                "runs": [{"at": d - first, "q": runs[d]} for d in sorted(runs)],
            })
        profile = {
            "id": gauge, "river": river, "place": place, "state": row["state"], "lat": float(row["lat"]), "lon": float(row["lon"]),
            "x": round(float(x[r]), 1), "y": round(float(y[r]), 1), "outline": outline_path(gauge),
            "area_km2": float(row["area_km2"]), "elevation_m": round(float(fact["elev_mean"])),
            "forest": round(float(fact["frac_forest"]), 2), "snow_share": round(float(fact["frac_snow"]), 2),
            "rain_mm_year": round(float(fact["p_mean"]) * 365), "nws_id": (record or {}).get("lid", ""),
            "levels": flows, "high": round(float(level[r] * to_cfs), 1),
            "overflow": {**overflow["rivers"][gauge], "tuning": overflow["tuning"]},
            "record": round(float(np.nanmax(data.flow[r]) * to_cfs), 1),
            "record_day": str(data.days[int(np.nanargmax(data.flow[r]))].date()),
            "usual_levels": list(USUAL), "usual": usual_flows(data, r),
            "model": {"scale": data.scale[r].tolist(), "facts": data.facts[r].tolist(), "cfs": to_cfs},
            "track": {k: [float(scores.loc[gauge, f"nse_{k}_day{d}"]) for d in (1, 3, 7)]
                      for k in ("forecaster", "persistence", "regression", "original_ann", "original_lstm")},
            "replays": sorted(events, key=lambda e: e["peak_day"], reverse=True),
        }
        (OUT / "rivers" / f"{gauge}.json").write_text(json.dumps(profile, separators=(",", ":")))
    shapes = state_shapes()
    (OUT / "map.json").write_text(json.dumps({"width": 975, "height": 610, "states": shapes}, separators=(",", ":")))
    (OUT / "gauges.json").write_text(json.dumps(listing, separators=(",", ":")))
    for name in ("test", "archive", "unseen", "overflow"):
        (OUT / f"{name}.json").write_text((RESULTS / f"{name}.json").read_text())
    # What the live forecast needs to carry on from where the training data ends.
    windows = [gridmet.window(basin.outline(g, CACHE / "basin" / f"{g}.json")) for g in table.index]
    centres = [basin.outline(g, CACHE / "basin" / f"{g}.json").representative_point() for g in table.index]
    keep = slice(len(data.days) - 150, None)
    np.savez_compressed(MODEL / "state.npz", gauges=data.gauges, days=data.days[keep].values, scale=data.scale,
                        facts=data.facts, area=data.area, latitude=data.latitude, weather=data.weather[:, keep],
                        states=data.states[:, keep], flow=data.flow[:, keep],
                        centre=np.array([(p.y, p.x) for p in centres]),
                        row=np.array([w.row for w in windows]), column=np.array([w.column for w in windows]),
                        weights=np.array([np.pad(w.weights, (0, 25 - len(w.weights))) for w in windows]),
                        nws=np.array([json.loads((OUT / "rivers" / f"{g}.json").read_text())["nws_id"] for g in table.index]))
    print(f"{len(listing)} rivers, {len(shapes)} states, quantiles {QUANTILES}")


if __name__ == "__main__":
    main()
