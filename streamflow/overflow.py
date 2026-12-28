"""The chance that a river overflows: on each of the next seven days, and at any time this week.

    python -m streamflow.overflow

A flood is about the highest moment of a day, but the forecast is each day's average flow. On
flashy rivers the two differ by a factor of two or more. So the chance is worked out for the
day's peak, using how far each river's own past flood peaks stood above that day's average.

Overflow level: the National Weather Service's minor-flood flow where it publishes one. For the
other rivers it is estimated as the peak reached about every second year, a usual stand-in for
the flow that fills a river's banks.

The odds are tuned on 2010-2014 and scored on 2014-2024. Real weather forecasts are less certain
than measured weather, so the odds are then adjusted on real forecasts of 2024-2025, if that helps
on other rivers in other months, and scored on real forecasts of 2025-2026.
The first run reads some 1,750 stretches of 15-minute readings from USGS, many in one request, and
keeps them. If the hourly limit of USGS is used up, it waits as long as USGS asks.

Writes models/overflow.json and results/overflow.json.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from . import infer
from .adapt import PRACTISED, Archive, average, folds
from .dataset import Dataset, load
from .download import gauges
from .features import to_z
from .model import HORIZON
from .paths import CACHE, MODEL, RESULTS
from .sources import nws, usgs
from .sources.http import SourceError
from .train import RUNS, Windows, grid, restore

FILE = MODEL / "overflow.json"
SHARES = (0.1, 0.3, 0.5, 0.7, 0.9)  # which of the river's past peak-to-average ratios to use
BATCH = 300  # days of readings in one request
EVERY = {"validation": 1, "test": 2}  # score every second day of the ten test years, to save time


# ---- each river's level -------------------------------------------------------------------

def rivers(data: Dataset, peaks: pd.DataFrame) -> list[dict]:
    """Overflow level in ft3/s, where it comes from, and past ratios of peak to daily average."""
    out = []
    for r, gauge in enumerate(data.gauges):
        mine = peaks[(peaks["gauge"] == gauge) & peaks["year"].between(1982, 2010)]  # training years only
        official = nws.flood_flows(nws.gauge(gauge, CACHE / "nws" / f"{gauge}.json")).get("minor")
        exact = mine[~mine["daily_only"]]
        mean = data.flow[r, data.days.get_indexer(exact["day"])] * data.cfs(r)
        ratio = (exact["peak"].to_numpy() / np.where(mean > 0, mean, np.nan))
        ratio = np.clip(ratio[np.isfinite(ratio)], 1, 10)
        out.append({"level": float(f"{official or mine['peak'].median():.4g}"), "official": bool(official),
                    "ratios": np.quantile(ratio, SHARES).round(3).tolist()})
    return out


# ---- tuning -------------------------------------------------------------------------------

def fit(columns: list[np.ndarray], happened: np.ndarray) -> list[float]:
    """Logistic regression with slopes that cannot turn negative."""
    x = np.stack([np.ones(len(happened)), *columns], 1)
    keep = list(range(x.shape[1]))
    while True:
        weights = np.zeros(len(keep))
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(x[:, keep] @ weights, -30, 30)))
            slope = x[:, keep].T @ (happened - p) - 1e-3 * weights
            step = np.linalg.solve((x[:, keep] * (p * (1 - p))[:, None]).T @ x[:, keep] + 1e-3 * np.eye(len(keep)), slope)
            weights += np.clip(step, -2, 2)
            if np.abs(step).max() < 1e-8:
                break
        bad = [k for k, w in zip(keep, weights) if k and w < 0]
        if not bad:
            out = np.zeros(x.shape[1])
            out[keep] = weights
            return out.round(5).tolist()
        keep.remove(bad[0])


def adjust(tune: dict, raw: np.ndarray, ahead: np.ndarray, week: np.ndarray) -> dict:
    """The same odds, shifted and scaled to suit other forecasts: two numbers each, as floods are few."""
    days, whole = infer.flood_tuned(raw, tune)
    known, ok = np.isfinite(ahead), np.isfinite(week)
    out = {}
    for name, chance, happened in (("day", days[known], ahead[known]), ("week", whole[ok], week[ok])):
        shift, scale = fit([infer.logit(chance)], happened)
        first, *rest = tune[name]
        out[name] = [round(shift + scale * first, 5), *(round(scale * w, 5) for w in rest)]
    return out


def for_real_forecasts(data: Dataset, table: list[dict], happened: np.ndarray, tune: dict) -> tuple[dict, dict]:
    """(odds to use with real forecasts, how the choice was made). Looks at water year 2025 only."""
    kept = np.load(PRACTISED)
    river, day = kept["river"], kept["day"]
    raw = raw_chances(data, table, river, kept["z"])
    ahead, week, over = outcomes(happened, river, day)
    before, after = infer.flood_tuned(raw, tune)[1], np.full(len(river), np.nan)
    for learn, check in folds(data, river, day, np.unique(river)):
        after[check] = infer.flood_tuned(raw[check], adjust(tune, raw[learn], ahead[learn], week[learn]))[1]
    use = np.isfinite(after) & np.isfinite(week) & ~over
    old, new = score(before[use], week[use], river[use]), score(after[use], week[use], river[use])
    helps = new["skill"] > old["skill"]
    return (adjust(tune, raw, ahead, week) if helps else tune), {"adjusted": helps, "before": old, "after": new}


# ---- what really happened -----------------------------------------------------------------

def floods(data: Dataset, table: list[dict], peaks: pd.DataFrame) -> np.ndarray:
    """(river, day): 1 where the river passed its level, 0 where it did not, NaN where unknown.

    The daily average and the yearly peak settle most days. The rest, days that came near the
    level in a year that had a flood, are settled by the 15-minute record.
    """
    year = np.asarray(data.days.year + (data.days.month >= 10))
    recent = data.days >= "2010-10-01"
    lon = gauges()["lon"].to_numpy()
    out, asks = np.zeros(data.flow.shape, np.float32), []
    for r, (gauge, river) in enumerate(zip(data.gauges, table)):
        flow, level = data.flow[r] * data.cfs(r), river["level"]
        mine = peaks[(peaks["gauge"] == gauge) & ~peaks["daily_only"]]
        calm = np.isin(year, mine.loc[mine["peak"] < level, "year"])
        near = flow >= level / min(max(1.25 * river["ratios"][-1], 1.2), 8)
        out[r, near & ~calm] = np.nan
        out[r, ~np.isfinite(flow)] = np.nan
        out[r, (flow >= level) | np.isin(data.days, mine.loc[mine["peak"] >= level, "day"])] = 1
        open_days = np.flatnonzero(np.isnan(out[r]) & np.isfinite(flow) & recent)
        for run in np.split(open_days, np.flatnonzero(np.diff(open_days) > 15) + 1):
            if len(run):
                asks += [(r, gauge, part[0], part[-1]) for part in np.array_split(run, (run[-1] - run[0]) // 300 + 1)]
    file = CACHE / "peaks" / "days.json"
    known = json.loads(file.read_text()) if file.exists() else {}

    def key(ask):
        return f"{ask[1]} {data.days[ask[2]].date()} {data.days[ask[3]].date()}"

    todo = sorted((a for a in asks if key(a) not in known), key=lambda a: a[2])  # by date: one request may span 1,100 days
    batches, size = [], BATCH
    for ask in todo:
        days = ask[3] - ask[2] + 2
        if size + days > BATCH or len(batches[-1]) >= 25 or ask[3] - batches[-1][0][2] > 1000:
            batches.append([])
            size = 0
        batches[-1].append(ask)
        size += days
    print(f"{len(asks)} stretches of 15-minute readings, {len(todo)} still to fetch in {len(batches)} requests", flush=True)
    for n, batch in enumerate(batches, 1):
        wanted = [(gauge, data.days[first], data.days[last], round(lon[r] / 15)) for r, gauge, first, last in batch]
        try:
            tops = usgs.highest_by_day(wanted)
        except SourceError as error:
            if not error.wait:
                raise
            print(f"  {error}", flush=True)
            time.sleep(error.wait + 5)
            tops = usgs.highest_by_day(wanted)
        known.update({key(ask): {str(d.date()): float(v) for d, v in top.dropna().items()} for ask, top in zip(batch, tops)})
        file.write_text(json.dumps(known))
        print(f"  {n} of {len(batches)}", flush=True)

    for ask in asks:
        r, tops = ask[0], known[key(ask)]
        at = data.days.get_indexer(pd.to_datetime(list(tops)))
        values = np.array(list(tops.values()))
        unknown = np.isnan(out[r, at])
        out[r, at[unknown]] = values[unknown] >= table[r]["level"]
    return out


# ---- scores -------------------------------------------------------------------------------

def forecasts(data: Dataset, period: str):
    """(river, issue day, quantiles) of one period, from the networks the app uses for it."""
    windows = Windows(data)
    if period == "archive":
        store = Archive(data)
        river, day, last, future = store.samples("archive", np.arange(len(store.rivers)))
        models = [restore(p) for p in sorted(RUNS.glob("adapted_*.pt"))]
        z = infer.apply_stretch(average(models, windows, river, day, last=last, future=future), infer.Ensemble().stretch)
        return river.numpy(), day.numpy(), z
    river, day = grid(data, period, np.arange(len(data.gauges)), every=EVERY[period])
    file = RUNS / f"overflow_{period}.npy"  # depends only on the trained networks
    newest = max(p.stat().st_mtime for p in RUNS.glob("member_*.pt"))
    if not file.exists() or file.stat().st_mtime < newest:
        np.save(file, average([restore(p) for p in sorted(RUNS.glob("member_*.pt"))], windows, river, day))
    return river.numpy(), day.numpy(), np.load(file)


def raw_chances(data, table, river, z) -> np.ndarray:
    out = np.empty(z.shape[:2])
    for r in np.unique(river):
        out[river == r] = infer.flood_daily(z[river == r], table[r], data.scale[r], data.cfs(r))
    return out


def outcomes(happened: np.ndarray, river, day):
    """What followed each forecast: by day, in the week, and whether the river was over already."""
    ahead = happened[river[:, None], day[:, None] + np.arange(1, HORIZON + 1)]
    week = np.where(np.nanmax(np.c_[ahead, np.zeros(len(ahead))], 1) == 1, 1, np.where(np.isnan(ahead).any(1), np.nan, 0))
    return ahead, week, happened[river, day] == 1


def score(chance: np.ndarray, happened: np.ndarray, river: np.ndarray) -> dict:
    """Brier skill against knowing each river's own flood frequency in this very period."""
    ok = np.isfinite(happened)
    chance, happened, river = chance[ok], happened[ok], river[ok]
    usual = np.zeros(len(chance))
    for r in np.unique(river):
        usual[river == r] = happened[river == r].mean()
    edges = np.array([0, .01, .03, .1, .2, .3, .5, .7, .9, 1.0001])
    which = np.digitize(chance, edges) - 1
    said = {}
    for cut in (0.2, 0.3, 0.5):
        yes = chance >= cut
        said[str(cut)] = {"caught": round(float(happened[yes].sum() / max(happened.sum(), 1)), 4),
                          "false": round(float(1 - happened[yes].mean()), 4) if yes.any() else None, "warnings": int(yes.sum())}
    return {"cases": len(chance), "floods": int(happened.sum()), "rivers_with_floods": len(np.unique(river[happened == 1])),
            "mean_chance": round(float(chance.mean()), 5), "happened": round(float(happened.mean()), 5),
            "skill": round(float(1 - np.mean((chance - happened) ** 2) / max(np.mean((usual - happened) ** 2), 1e-12)), 4),
            "warnings_at": said,
            "reliability": [[round(float(chance[which == b].mean()), 4), round(float(happened[which == b].mean()), 4),
                             int((which == b).sum())] for b in range(len(edges) - 1) if (which == b).any()]}


def main() -> None:
    torch.set_num_threads(6)
    data = load()
    peaks = usgs.annual_peaks(list(data.gauges), CACHE / "peaks")
    table = rivers(data, peaks)
    happened = floods(data, table, peaks)
    river, day, z = forecasts(data, "validation")
    raw = raw_chances(data, table, river, z)
    ahead, week, _ = outcomes(happened, river, day)
    known, ok = np.isfinite(ahead), np.isfinite(week)
    tune = {"day": fit([infer.logit(raw[known])], ahead[known]),
            "week": fit([infer.logit(raw.max(1))[ok], infer.logit(1 - np.prod(1 - raw, 1))[ok]], week[ok])}
    print("tuning", tune, flush=True)
    real, choice = for_real_forecasts(data, table, happened, tune)
    print("for real forecasts", real, "\n  week before", choice["before"], "\n  week after ", choice["after"], flush=True)
    report = {"note": "A flood is a moment at or above the overflow level. Weeks are the seven days after the forecast.",
              "official_levels": sum(t["official"] for t in table), "rivers": len(table),
              "median_ratio": round(float(np.median([t["ratios"][2] for t in table])), 3), "tuning": tune,
              "real_tuning": real, "choice": choice, "periods": {}}
    official = np.array([t["official"] for t in table])
    for period in ("validation", "test", "archive"):
        river, day, z = forecasts(data, period)
        raw = raw_chances(data, table, river, z)
        ahead, week, over = outcomes(happened, river, day)
        chance, whole = infer.flood_tuned(raw, real if period == "archive" else tune)
        plain = np.stack([infer.chance_above(z[:, k], [to_z(table[r]["level"] / data.cfs(r), data.scale[r]) for r in river])
                          for k in range(HORIZON)], 1)
        rows = {"week": (whole, week, ~over), "week_all": (whole, week, over | ~over), "week_official": (whole, week, ~over & official[river]),
                "week_estimated": (whole, week, ~over & ~official[river]), "week_daily_average": (plain.max(1), week, ~over),
                "week_unadjusted": (infer.flood_tuned(raw, tune)[1], week, ~over),
                **{f"day{k + 1}": (chance[:, k], ahead[:, k], ~over) for k in range(HORIZON)}}
        report["periods"][period] = {"first_day": str(data.days[day.min() + 1].date()), "last_day": str(data.days[day.max() + HORIZON].date()),
                                     "unknown_weeks": round(float(np.isnan(week).mean()), 4),
                                     **{name: score(c[use], h[use], river[use]) for name, (c, h, use) in rows.items()}}
        for name in rows:
            s = report["periods"][period][name]
            print(f"{period:11s}{name:20s} floods {s['floods']:5d} skill {s['skill']:.3f} said {s['mean_chance']:.4f} was {s['happened']:.4f} "
                  f"at 30%: caught {s['warnings_at']['0.3']['caught']:.2f} false {s['warnings_at']['0.3']['false']}", flush=True)
        print("  ", report["periods"][period]["week"]["reliability"], flush=True)
    FILE.write_text(json.dumps({"tuning": real, "rivers": dict(zip(map(str, data.gauges), table))}, separators=(",", ":")))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "overflow.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
