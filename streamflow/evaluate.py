"""Score the forecaster against every baseline on years none of them trained on.

    python -m streamflow.evaluate test       # 2014-2024, measured weather, all 120 rivers
    python -m streamflow.evaluate archive    # 2025-2026, weather forecasts as issued, 80 rivers
    python -m streamflow.evaluate unseen     # 20 rivers left out of training altogether
    python -m streamflow.evaluate choices    # 2010-2014, the settings that were compared

The first three write results/<name>.json (summary) and results/<name>_rivers.csv (one row per river).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import baselines, infer
from .adapt import Archive, average, targets
from .dataset import Dataset, load
from .download import gauges
from .features import from_z
from .model import HORIZON, MIDDLE, QUANTILES
from .paths import RESULTS
from .train import RUNS, Windows, grid, held_out, restore


# ---- scores -------------------------------------------------------------------------------

def nse(predicted, observed) -> float:
    """Nash-Sutcliffe efficiency: 1 is perfect, 0 is no better than the mean flow."""
    return float(1 - np.sum((predicted - observed) ** 2) / np.sum((observed - observed.mean()) ** 2))


def kge(predicted, observed) -> float:
    """Kling-Gupta efficiency: correlation, variability and bias in one number."""
    if predicted.std() == 0:
        return float("nan")
    r = np.corrcoef(predicted, observed)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (predicted.std() / observed.std() - 1) ** 2
                             + (predicted.mean() / observed.mean() - 1) ** 2))


def per_river(predicted, observed, river, score) -> np.ndarray:
    """(river, lead) table of a score, over the days where flow was observed."""
    names = np.unique(river)
    table = np.full((len(names), HORIZON), np.nan)
    for i, r in enumerate(names):
        mine = river == r
        for lead in range(HORIZON):
            good = np.isfinite(observed[mine, lead]) & np.isfinite(predicted[mine, lead])
            if good.sum() > 100:
                table[i, lead] = score(predicted[mine, lead][good], observed[mine, lead][good])
    return table


def alarms(chance: np.ndarray, happened: np.ndarray, known: np.ndarray, cut: float) -> dict:
    """Detection rate, false-alarm ratio and critical success index of 'chance >= cut'."""
    said = chance >= cut
    hit = float((said & happened & known).sum())
    miss = float((~said & happened & known).sum())
    false = float((said & ~happened & known).sum())
    return {"events": int(hit + miss), "detected": hit / max(hit + miss, 1),
            "false_alarms": false / max(hit + false, 1), "csi": hit / max(hit + miss + false, 1)}


def high_flow(data: Dataset) -> np.ndarray:
    """Per river, the flow reached about once in two years: median of the yearly peaks."""
    span = data.span("train")
    year = data.days[span].year + (data.days[span].month >= 10)
    known = np.where(np.isfinite(data.flow[:, span]), data.flow[:, span], -np.inf)
    peaks = [known[:, year == y].max(axis=1) for y in np.unique(year)]
    peaks = [np.where(np.isfinite(p), p, np.nan) for p in peaks]
    return np.nanmedian(np.stack(peaks), axis=0)


def rounded(values, digits: int = 4):
    return np.round(np.asarray(values, float), digits).tolist()


def summarise(data: Dataset, name: str, river, day, z, rivals: dict, note: str) -> dict:
    """Everything the README and the app show about one experiment."""
    truth_z = targets(data, river, day)
    truth = data.flow[river[:, None], day[:, None] + np.arange(1, HORIZON + 1)]
    scale = data.scale[river].T
    flow = from_z(z.reshape(len(z), -1), [s[:, None] for s in scale]).reshape(z.shape)
    methods = {"forecaster": flow[..., MIDDLE], **rivals}
    names = np.unique(river)
    known = np.isfinite(truth)
    report = {"name": name, "note": note, "rivers": len(names), "forecasts": int(len(river)),
              "first_day": str(data.days[day.min() + 1].date()), "last_day": str(data.days[day.max() + HORIZON].date()),
              "methods": {}}
    base = per_river(rivals["persistence"], truth, river, lambda p, o: float(np.mean((p - o) ** 2)))
    tables = {}
    for method, predicted in methods.items():
        scores = per_river(predicted, truth, river, nse)
        error = per_river(predicted, truth, river, lambda p, o: float(np.mean((p - o) ** 2)))
        absolute = per_river(predicted, truth, river, lambda p, o: float(np.mean(np.abs(p - o)) / o.mean()))
        skill = 1 - error / np.maximum(base, 1e-12)
        tables[method] = scores
        report["methods"][method] = {
            "nse_median": rounded(np.nanmedian(scores, 0)), "nse_q25": rounded(np.nanquantile(scores, 0.25, 0)),
            "nse_q75": rounded(np.nanquantile(scores, 0.75, 0)),
            "kge_median": rounded(np.nanmedian(per_river(predicted, truth, river, kge), 0)),
            "relative_error_median": rounded(np.nanmedian(absolute, 0)),
            "skill_over_persistence": rounded(np.nanmedian(skill, 0)),
            "rivers_beating_persistence": rounded((skill > 0).mean(0)),
        }
    report["rivers_best"] = rounded([np.mean(np.nanargmax(np.stack([tables[m][:, k] for m in methods]), 0) == 0)
                                     for k in range(HORIZON)])
    levels = np.array(QUANTILES)
    report["calibration"] = {
        "levels": levels.tolist(),
        "share_below": [rounded([(truth_z[known[:, k], k] <= z[known[:, k], k, q]).mean()
                                 for q in range(len(levels))]) for k in range(HORIZON)],
        "inside_50": rounded([np.mean((truth_z[:, k] >= z[:, k, 3]) & (truth_z[:, k] <= z[:, k, 5]), where=known[:, k])
                              for k in range(HORIZON)]),
        "inside_90": rounded([np.mean((truth_z[:, k] >= z[:, k, 1]) & (truth_z[:, k] <= z[:, k, 7]), where=known[:, k])
                              for k in range(HORIZON)]),
    }
    report["events"] = events(data, river, day, z, truth, known, rivals)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=1))
    table = gauges().iloc[names][["name", "state", "area_km2"]].copy()
    for method in methods:
        for lead in (1, 3, 7):
            table[f"nse_{method}_day{lead}"] = np.round(tables[method][:, lead - 1], 4)
    table.to_csv(RESULTS / f"{name}_rivers.csv")
    return report


def events(data, river, day, z, truth, known, rivals) -> dict:
    """Can it warn of high water? Counts only rises: days when flow was still below the level."""
    level = high_flow(data)[river]
    offset, mean, spread = data.scale[river].T
    level_z = (np.log(level + offset) - mean) / spread
    now = rivals["persistence"][:, 0]
    below = now < level
    out = {"definition": "flow above the two-year flood level when it is still below it on the issue day"}
    for lead in range(HORIZON):
        chance = np.empty(len(z))
        order = z[:, lead]
        for i in np.flatnonzero(below):
            chance[i] = infer.chance_above(order[i:i + 1], level_z[i])[0]
        chance[~below] = 0
        happened = truth[:, lead] >= level
        use = known[:, lead] & below
        row = {"forecaster_30": alarms(chance, happened, use, 0.3), "forecaster_50": alarms(chance, happened, use, 0.5)}
        for method, predicted in rivals.items():
            row[method] = alarms(predicted[:, lead] / level, happened, use, 1.0)
        bins = np.array([0, .02, .05, .1, .2, .3, .5, .7, .9, 1.0001])
        which = np.digitize(chance[use], bins) - 1
        row["reliability"] = [[round(float(chance[use][which == b].mean()), 4), round(float(happened[use][which == b].mean()), 4),
                               int((which == b).sum())] for b in range(len(bins) - 1) if (which == b).any()]
        out[f"day{lead + 1}"] = row
    return out


# ---- experiments --------------------------------------------------------------------------

def rivals_for(data: Dataset, river, day, coming=None) -> dict:
    out = {"persistence": baselines.persistence(data, river, day)}
    usual = baselines.climatology(data)
    out["climatology"] = usual[river[:, None], data.days.day_of_year.to_numpy()[day[:, None] + np.arange(1, HORIZON + 1)]]
    out["regression"] = baselines.Regression(data).predict(river, day, coming)
    for kind in ("ann", "lstm"):
        with np.load(RUNS / f"original_{kind}.npz") as saved:
            out[f"original_{kind}"] = saved["flow"][river, day]  # stored as (river, all days, 7)
    return out


def fit_originals(kind: str) -> None:
    """Train the first version's network for every river and store its forecasts."""
    torch.set_num_threads(3)
    data, began = load(), time.time()

    def log(epoch, error):
        if epoch % 20 == 0:
            print(f"{kind} epoch {epoch} error {error:.2e} {time.time() - began:.0f}s", flush=True)

    model = baselines.Original(data, kind, log=log)
    first = data.span("test").start - 1
    days = np.arange(first, len(data.days))
    flow = np.full((len(data.gauges), len(data.days), HORIZON), np.nan, np.float32)
    river = np.repeat(np.arange(len(data.gauges)), len(days))
    flow[:, first:] = model.predict(river, np.tile(days, len(data.gauges))).reshape(len(data.gauges), len(days), HORIZON)
    np.savez(RUNS / f"original_{kind}.npz", flow=flow)


def members(pattern: str):
    found = [restore(p) for p in sorted(RUNS.glob(pattern))]
    if not found:
        sys.exit(f"no trained members match {pattern}; run streamflow.train first")
    return found


def test(data: Dataset) -> dict:
    windows = Windows(data)
    river, day = grid(data, "test", np.arange(len(data.gauges)))
    z = average(members("member_*.pt"), windows, river, day)
    river, day = river.numpy(), day.numpy()
    return summarise(data, "test", river, day, z, rivals_for(data, river, day),
                     "Measured weather for the coming week. Water years 2015 to 2024.")


def archive(data: Dataset) -> dict:
    windows, store = Windows(data), Archive(data)
    river, day, last, future = store.samples("archive", np.arange(len(store.rivers)))
    model = infer.Ensemble()
    z = infer.apply_stretch(average(members("adapted_*.pt"), windows, river, day, last=last, future=future), model.stretch)
    plain = average(members("member_*.pt"), windows, river, day, last=last, future=future)
    perfect = average(members("member_*.pt"), windows, river, day)
    river, day = river.numpy(), day.numpy()
    rivals = rivals_for(data, river, day, coming=future.numpy())
    back = [s[:, None] for s in data.scale[river].T]
    rivals["before_adapting"] = from_z(plain[..., MIDDLE], back)
    rivals["perfect_weather"] = from_z(perfect[..., MIDDLE], back)
    return summarise(data, "archive", river, day, z, rivals,
                     "Weather forecasts exactly as issued one to seven days ahead. Water year 2026.")


def unseen(data: Dataset) -> dict:
    windows = Windows(data)
    rivers = np.flatnonzero(held_out(len(data.gauges)))
    river, day = grid(data, "test", rivers)
    z = average(members("unseen_*.pt"), windows, river, day)
    same = average(members("member_1.pt"), windows, river, day)
    river, day = river.numpy(), day.numpy()
    rivals = rivals_for(data, river, day)
    rivals["trained_on_them"] = from_z(same[..., MIDDLE], [s[:, None] for s in data.scale[river].T])
    return summarise(data, "unseen", river, day, z, rivals,
                     "Twenty rivers the model never trained on. Measured weather, water years 2015 to 2024.")


def choices(data: Dataset) -> None:
    """Every trained network on the validation years: the only scores used to choose anything."""
    windows = Windows(data)
    river, day = grid(data, "validation", np.arange(len(data.gauges)), every=9)
    r, d = river.numpy(), day.numpy()
    truth = data.flow[r[:, None], d[:, None] + np.arange(1, HORIZON + 1)]
    back = [s[:, None] for s in data.scale[r].T]
    known = {"persistence": (baselines.persistence(data, r, d), {}), "regression": (baselines.Regression(data).predict(r, d), {})}
    outputs = {}
    for path in sorted(RUNS.glob("try_*.pt")) + sorted(RUNS.glob("member_*.pt")):
        outputs[path.stem] = average([restore(path)], windows, river, day)
        run = json.loads(path.with_suffix(".json").read_text())
        known[path.stem] = (from_z(outputs[path.stem][..., MIDDLE], back),
                            {k: run[k] for k in ("hidden", "steps", "flow_weight", "rate", "batch_size", "issues", "seed")})
    ours = np.mean([z for name, z in outputs.items() if name.startswith("member")], axis=0)
    known["average_of_members"] = (from_z(ours[..., MIDDLE], back), {})
    rows = {}
    for name, (flow, settings) in known.items():
        absolute = per_river(flow, truth, r, lambda p, o: float(np.mean(np.abs(p - o)) / o.mean()))
        rows[name] = {**settings, "relative_error_median": rounded(np.nanmedian(absolute, 0)),
                      "nse_median": rounded(np.nanmedian(per_river(flow, truth, r, nse), 0))}
        print(f"{name:20s} error {np.mean(rows[name]['relative_error_median']):.4f}  NSE {np.mean(rows[name]['nse_median']):.4f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "choices.json").write_text(json.dumps(
        {"note": "Water years 2011 to 2014, every ninth day. Averages in the README are over the seven days.", "runs": rows}, indent=1))


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "test"
    if what in ("ann", "lstm"):
        fit_originals(what)
        return
    torch.set_num_threads(6)
    if what == "choices":
        choices(load())
        return
    began = time.time()
    report = {"test": test, "archive": archive, "unseen": unseen}[what](load())
    print(f"{report['rivers']} rivers, {report['forecasts']:,} forecasts, {time.time() - began:.0f}s")
    for method, scores in report["methods"].items():
        print(f"{method:18s} NSE " + " ".join(f"{v:6.3f}" for v in scores["nse_median"]))
    print("inside the 90% band", report["calibration"]["inside_90"])
    for lead in (1, 3, 7):
        row = report["events"][f"day{lead}"]
        print(f"high water, day {lead}:", {k: {a: round(b, 2) for a, b in v.items()} for k, v in row.items() if k != "reliability"})


if __name__ == "__main__":
    main()
