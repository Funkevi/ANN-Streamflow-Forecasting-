"""Make today's forecast for every river.

    python -m streamflow.forecast

Reads the latest river levels (USGS), measured weather (gridMET), the weather forecast
(Open-Meteo) and official river forecasts (NWS), runs the model and writes data/live/, or
web/live/ with --publish, for a website.
A source that is down costs detail, not the whole run; what is missing is recorded in
today.json and shown in the app.
"""

from __future__ import annotations

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import infer, track
from .features import from_z, to_z, weather_features
from .paths import DATA, LIVE, MODEL, SHIPPED, WEB
from .sources import gridmet, nws, openmeteo, usgs
from .sources.http import SourceError, get

SHOWN = 120  # days of history the app and the model use
STATE = DATA / "live_state.npz"


class State:
    """Weather and flow history up to the last good day, carried from run to run."""

    def __init__(self):
        fresh = MODEL / "state.npz"
        with np.load(fresh) as saved:
            self.fixed = {k: saved[k] for k in ("gauges", "scale", "facts", "area", "latitude", "centre", "row",
                                                "column", "weights", "nws")}
            self.days, self.weather, self.states = saved["days"], saved["weather"], saved["states"]
            self.flow = saved["flow"]
        if STATE.exists():
            with np.load(STATE) as saved:
                if saved["days"][-1] > self.days[-1]:
                    self.days, self.weather, self.states = saved["days"], saved["weather"], saved["states"]
                    self.flow = saved["flow"]
        self.days = pd.DatetimeIndex(self.days)
        self.gauges = [str(g) for g in self.fixed["gauges"]]

    def window(self, i: int) -> gridmet.Window:
        row, column = (tuple(int(v) for v in self.fixed[k][i]) for k in ("row", "column"))
        cells = np.prod([(last - first) // step + 1 for first, step, last in (row, column)])
        return gridmet.Window(row, column, tuple(self.fixed["weights"][i][:cells]))

    def save(self) -> None:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(STATE, days=self.days.values, weather=self.weather, states=self.states, flow=self.flow)


def measured_weather(state: State, tell: Callable) -> int:
    """Add days that gridMET has published since the state was saved. Returns how many."""
    newest = gridmet.days_available()
    first = (state.days[-1] - gridmet.ORIGIN).days + 1
    if newest <= first:
        return 0
    done = 0

    def one(i: int) -> np.ndarray:
        nonlocal done
        table = gridmet.weather(state.window(i), first, newest - 1)
        done += 1
        if done % 10 == 0:
            tell("Reading measured weather", done / len(state.gauges))
        return table.to_numpy()

    with ThreadPoolExecutor(2) as pool:
        fresh = np.stack(list(pool.map(one, range(len(state.gauges)))))
    usable = np.isfinite(fresh).all((0, 2))
    count = int(np.argmin(usable)) if not usable.all() else len(usable)
    if count:
        extend(state, fresh[:, :count])
    return count


def extend(state: State, weather: np.ndarray) -> None:
    days = pd.date_range(state.days[-1] + pd.Timedelta(days=1), periods=weather.shape[1])
    pack, wet = state.states[:, -1].T
    _, states = weather_features(*np.moveaxis(weather, -1, 0), days.day_of_year.to_numpy(),
                                 state.fixed["latitude"][:, None], pack, wet)
    keep = slice(-(SHOWN + 30), None)
    state.days = state.days.append(days)[keep]
    state.weather = np.concatenate([state.weather, weather], 1)[:, keep].astype(np.float32)
    state.states = np.concatenate([state.states, states], 1)[:, keep].astype(np.float32)
    empty = np.full((len(state.gauges), len(days)), np.nan, np.float32)
    state.flow = np.concatenate([state.flow, empty], 1)[:, keep]


def recent_flow(gauges: list[str], first: str, last: str) -> dict[str, pd.Series]:
    """Daily mean flow in ft3/s for many gauges."""
    out = {}
    for i in range(0, len(gauges), 40):
        raw = get(f"{usgs.API}/daily/items", {
            "f": "csv", "parameter_code": "00060", "statistic_id": "00003", "limit": 50000,
            "monitoring_location_id": ",".join(f"USGS-{g}" for g in gauges[i:i + 40]),
            "time": f"{first}/{last}", "skipGeometry": "true",
            "properties": "monitoring_location_id,time,value,approval_status,qualifier",
        }, timeout=90).content
        if not raw.strip():
            continue
        table = pd.read_csv(io.BytesIO(raw), dtype={"monitoring_location_id": str, "qualifier": str})
        for name, part in table.groupby("monitoring_location_id"):
            buffer = part.drop(columns="monitoring_location_id").to_csv(index=False).encode()
            out[name[5:]] = usgs.parse_daily(buffer)["flow"]
    return out


def readings_now(gauges: list[str]) -> dict[str, dict]:
    """The latest instantaneous reading at each gauge, if it is less than a day old."""
    out = {}
    for i in range(0, len(gauges), 40):
        reply = get(f"{usgs.API}/latest-continuous/items", {
            "f": "json", "parameter_code": "00060", "limit": 1000, "skipGeometry": "true",
            "monitoring_location_id": ",".join(f"USGS-{g}" for g in gauges[i:i + 40]),
        }).json()
        for feature in reply["features"]:
            p = feature["properties"]
            when = pd.Timestamp(p["time"])
            try:
                value = float(p["value"])
            except (TypeError, ValueError):
                continue
            if value >= 0 and pd.Timestamp.now(tz="UTC") - when < pd.Timedelta(days=1):
                out[p["monitoring_location_id"][5:]] = {"flow": value, "time": when.isoformat()}
    return out


def flooding_since(now: dict | None, level: float, issued: pd.Timestamp, lon: float) -> int | None:
    """Which forecast day (0 to 6) the latest reading falls in, if the river stands at its flood level."""
    if not now or now["flow"] < level:
        return None
    local = pd.Timestamp(now["time"]).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=round(lon / 15))
    day = (local.normalize() - issued).days - 1
    return day if 0 <= day < infer.HORIZON else None


def neat(values, digits: int = 4) -> list:
    return [None if not np.isfinite(v) else float(f"{v:.{digits}g}") for v in np.asarray(values, float).ravel()]


def quietly(name: str, missing: list[str], job: Callable, fallback):
    try:
        return job()
    except (SourceError, KeyError, ValueError) as error:
        missing.append(name)
        print(f"{name} unavailable: {error}", file=sys.stderr)
        return fallback


def run(tell: Callable[[str, float], None] = lambda text, share: None, out: Path = LIVE) -> dict:
    """Forecast every river. `tell(text, share)` reports progress."""
    state, missing = State(), []
    gauges, fixed = state.gauges, state.fixed
    tell("Reading measured weather", 0.0)
    quietly("measured weather (gridMET)", missing, lambda: measured_weather(state, tell), 0)

    # Weather after the last measured day comes from the forecast service.
    tell("Reading the weather forecast", 0.0)
    places = [tuple(c) for c in fixed["centre"]]
    today = pd.Timestamp(datetime.now(timezone.utc)).tz_convert("Etc/GMT+7").tz_localize(None).normalize()
    gap = max((today - state.days[-1]).days + 1, 3)
    if gap > 90:
        raise SourceError("The saved river history is over 90 days old and gridMET is unavailable")
    outlook = [t for i in range(0, len(places), 60) for t in openmeteo.current(places[i:i + 60], past_days=gap)]
    first_open = state.days[-1] + pd.Timedelta(days=1)

    tell("Reading river levels", 0.0)
    start = state.days[-SHOWN]
    flows = recent_flow(gauges, str(start.date()), str(today.date()))
    now = quietly("current readings (USGS)", missing, lambda: readings_now(gauges), {})
    with ThreadPoolExecutor(6) as pool:
        official = dict(zip(gauges, pool.map(lambda lid: nws.official_forecast(lid) if lid else [], fixed["nws"])))

    tell("Running the model", 0.0)
    model = infer.ensemble()
    # Yesterday is the last day with a complete daily mean; the forecast starts today.
    issue = today - pd.Timedelta(days=1)
    span = pd.date_range(issue - pd.Timedelta(days=SHOWN - 1), issue + pd.Timedelta(days=infer.HORIZON))
    before = pd.date_range(state.days[0], span[-1])
    rows = []
    for i, gauge in enumerate(gauges):
        weather = pd.DataFrame(state.weather[i].astype(float), index=state.days, columns=["rain", "tmax", "tmin"]).reindex(before)
        weather.loc[first_open:] = outlook[i].reindex(before[before >= first_open])
        measured = pd.Series(state.states[i, :, 0], index=state.days), pd.Series(state.states[i, :, 1], index=state.days)
        back = span[0] - pd.Timedelta(days=1)
        pack, wet = float(measured[0][back]), float(measured[1][back])
        part = weather.reindex(span)
        if part.isna().any().any():
            missing.append(f"weather forecast for {gauge}")
            continue
        inputs, _ = weather_features(part["rain"], part["tmax"], part["tmin"], span.day_of_year.to_numpy(),
                                     fixed["latitude"][i], pack, wet)
        flow = flows.get(gauge, pd.Series(dtype=float)).reindex(span[:SHOWN]).to_numpy(float)
        z = to_z(flow * usgs.CFS_TO_MM / fixed["area"][i], fixed["scale"][i])
        past, anchor = infer.past_inputs(inputs[:SHOWN], z)
        rows.append({"i": i, "gauge": gauge, "past": past, "future": inputs[SHOWN:], "anchor": anchor, "flow": flow,
                     "weather": part, "pack": pack, "wet": wet})
    if not rows:
        raise SourceError("no river had complete weather")
    z = model(np.stack([r["past"] for r in rows]), np.stack([r["future"] for r in rows]),
              np.stack([fixed["facts"][r["i"]] for r in rows]), np.array([r["anchor"] for r in rows]))
    return publish(out, rows, z, state, span, now, official, sorted(set(missing)))


def publish(out: Path, rows, z, state, span, now, official, missing) -> dict:
    fixed, stamp = state.fixed, datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "rivers").mkdir(parents=True, exist_ok=True)
    summary = {}
    for row, quantiles in zip(rows, z):
        i, gauge = row["i"], row["gauge"]
        to_cfs = fixed["area"][i] / usgs.CFS_TO_MM
        cfs = from_z(quantiles, fixed["scale"][i]) * to_cfs
        profile = json.loads((WEB / "data" / "rivers" / f"{gauge}.json").read_text())
        chance = lambda level: infer.chance_above(quantiles, float(to_z(level / to_cfs, fixed["scale"][i])))  # noqa: E731
        known = np.flatnonzero(np.isfinite(row["flow"]))
        age = int(SHOWN - 1 - known[-1]) if len(known) else SHOWN
        latest = float(row["flow"][known[-1]]) if len(known) else None
        week = min(span[SHOWN - 1].day_of_year // 7, 52)
        rank = None if latest is None else float(np.interp(latest, profile["usual"][week], profile["usual_levels"],
                                                           left=0.02, right=0.98))
        high = chance(profile["high"])
        over = profile["overflow"]
        flood, week_flood = infer.flood_tuned(infer.flood_daily(quantiles, over, fixed["scale"][i], to_cfs), over["tuning"])
        flooded = flooding_since(now.get(gauge), over["level"], span[SHOWN - 1], profile["lon"])
        if flooded is not None:  # it has already happened: no longer a chance
            flood[flooded] = week_flood = 1.0
        detail = {
            "id": gauge, "generated": stamp, "first": str(span[0].date()), "issued": str(span[SHOWN - 1].date()),
            "flow": neat(row["flow"]), "pack": round(row["pack"], 3), "wet": round(row["wet"], 4),
            "weather": [[round(float(v), 2) for v in line] for line in row["weather"].to_numpy()],
            "q": [neat(line) for line in cfs], "high_chance": neat(high, 3), "flood_chance": neat(flood, 3), "flood_week": neat(week_flood, 3)[0], "flooded": flooded,
            "now": now.get(gauge), "official": official.get(gauge, []), "flow_age": age,
        }
        (out / "rivers" / f"{gauge}.json").write_text(json.dumps(detail, separators=(",", ":")))
        summary[gauge] = {
            "flow": latest, "age": age, "rank": None if rank is None else round(rank, 3), "now": now.get(gauge),
            "middle": neat(cfs[:, infer.MIDDLE]), "low": neat(cfs[:, 1]), "top": neat(cfs[:, 7]),
            "recent": neat(row["flow"][-21:]), "high_chance": round(float(high.max()), 3),
            "flood_chance": round(float(week_flood), 3), "flood_days": neat(flood, 2),
        }
    report = {"generated": stamp, "issued": str(span[SHOWN - 1].date()), "measured_to": str(state.days[-1].date()),
              "missing": missing, "rivers": summary}
    track.keep(out / "history", span[SHOWN - 1], stamp, {g: [list(d) for d in zip(s["low"], s["middle"], s["top"])] for g, s in summary.items()})
    record = track.score(out / "history", {row["gauge"]: pd.Series(row["flow"], span[:SHOWN]) for row in rows})
    (out / "record.json").write_text(json.dumps(record, separators=(",", ":")))
    (out / "today.json").write_text(json.dumps(report, separators=(",", ":")))
    state.save()
    return report


def main(for_website: bool = False) -> None:
    def tell(text: str, share: float) -> None:
        print(f"  {text}{f' {share:.0%}' if share else ''}", flush=True)

    report = run(tell, SHIPPED if for_website else LIVE)
    print(f"{len(report['rivers'])} rivers forecast from {report['issued']}, measured weather to {report['measured_to']}")
    if report["missing"]:
        print("unavailable this time:", ", ".join(report["missing"]))


if __name__ == "__main__":
    main("--publish" in sys.argv)
