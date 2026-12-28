"""Draw the README charts from the result files. No number is typed in by hand.

    python tools/figures.py        (needs matplotlib and the finished evaluation)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "img"
INK, SOFT, LINE = "#0f2230", "#516573", "#d9e2e8"
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8b9aa5"
STYLE = {"forecaster": ("This model", BLUE), "regression": ("Regression", ORANGE), "original_lstm": ("Original LSTM", AQUA),
         "original_ann": ("Original ANN", VIOLET), "persistence": ("Tomorrow is like today", GRAY)}
DAYS = np.arange(1, 8)


def setup() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": next((n for n in ("Segoe UI", "Inter", "Arial") if n in names), "DejaVu Sans"), "font.size": 11,
        "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": LINE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": LINE, "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white",
        "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlepad": 12, "savefig.dpi": 170})


def label_ends(ax, ends: list[tuple[str, float, bool]], gap: float) -> None:
    """Names at the line ends, pushed apart where they would touch."""
    ends = sorted(ends, key=lambda e: e[1])
    at = [e[1] for e in ends]
    for i in range(1, len(at)):
        at[i] = max(at[i], at[i - 1] + gap)
    for (name, _, strong), y in zip(ends, at):
        ax.text(7.18, y, name, va="center", color=INK if strong else SOFT, fontweight="bold" if strong else "normal", clip_on=False)


def method_lines(ax, report: dict, key: str, methods, floor: float | None = None) -> None:
    ends = []
    for m in methods:
        name, colour = STYLE[m]
        values = np.array(report["methods"][m][key], float)
        if floor is not None:
            values = np.maximum(values, floor)
        strong = m == "forecaster"
        ax.plot(DAYS, values, color=colour, lw=3 if strong else 2, zorder=5 if strong else 3, solid_capstyle="round",
                marker="o" if strong else None, ms=7, mec="white", mew=1.5)
        ends.append((name, float(values[-1]), strong))
    low, high = ax.get_ylim()
    label_ends(ax, ends, (high - low) * 0.062)
    ax.set_xticks(DAYS)
    ax.set_xlabel("Days ahead")


def accuracy(test: dict) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6))
    left.set_ylim(0, None)
    left.set_title("Typical error, share of the river's average flow (lower is better)")
    top = max(max(test["methods"][m]["relative_error_median"]) for m in STYLE)
    left.set_ylim(0, top * 1.08)
    method_lines(left, test, "relative_error_median", STYLE)
    left.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    right.set_title("Nash-Sutcliffe skill (higher is better)")
    right.set_ylim(0, 1)
    method_lines(right, test, "nse_median", STYLE, floor=0)
    figure.tight_layout(w_pad=9, rect=(0, 0.045, 0.995, 1))
    figure.text(0.012, 0.012, f"Median of {test['rivers']} rivers, {test['forecasts']:,} forecasts, {test['first_day']} to {test['last_day']}. "
                "No method was trained on these years. Real USGS flow, gridMET weather. Skill below zero is drawn at zero.", color=SOFT, fontsize=9.5)
    figure.savefig(OUT / "accuracy.png", bbox_inches="tight")


def real_forecasts(archive: dict) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=(1.15, 1))
    STYLE["perfect_weather"] = ("If forecasts were perfect", VIOLET)
    methods = ["forecaster", "perfect_weather", "regression", "original_lstm", "persistence"]
    top = max(max(archive["methods"][m]["relative_error_median"]) for m in methods)
    left.set_ylim(0, top * 1.08)
    left.set_title("Error with weather forecasts exactly as issued")
    method_lines(left, archive, "relative_error_median", methods)
    left.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    levels = np.array(archive["calibration"]["levels"])
    right.plot([0, 1], [0, 1], color=GRAY, lw=1.4)
    for day, colour in ((1, BLUE), (4, AQUA), (7, ORANGE)):
        right.plot(levels, archive["calibration"]["share_below"][day - 1], color=colour, lw=2, marker="o", ms=7, mec="white", mew=1.5,
                   label=f"{day} day{'s' if day > 1 else ''} ahead")
    right.set_title("Are the ranges honest?")
    right.set_xlabel("What the model says")
    right.set_ylabel("How often it happened")
    right.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    right.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    right.legend(frameon=False, loc="upper left")
    figure.tight_layout(w_pad=11, rect=(0, 0.045, 0.995, 1))
    figure.text(0.012, 0.012, f"{archive['rivers']} rivers, {archive['forecasts']:,} forecasts, {archive['first_day']} to {archive['last_day']}, "
                "archived Open-Meteo forecasts one to seven days ahead.", color=SOFT, fontsize=9.5)
    figure.savefig(OUT / "real_forecasts.png", bbox_inches="tight")


def high_water(test: dict) -> None:
    figure, ax = plt.subplots(figsize=(9.5, 4.3))
    rows = {"This model": ("forecaster_30", BLUE), "Regression": ("regression", ORANGE), "Original LSTM": ("original_lstm", AQUA)}
    width = 0.24
    for k, (name, (key, colour)) in enumerate(rows.items()):
        values = [test["events"][f"day{d}"][key]["detected"] for d in DAYS]
        bars = ax.bar(DAYS + (k - 1) * (width + 0.02), values, width, color=colour, label=name)
        if k == 0:
            ax.bar_label(bars, [f"{v:.0%}" for v in values], padding=3, color=INK, fontsize=9.5)
    false = [test["events"][f"day{d}"]["forecaster_30"]["false_alarms"] for d in DAYS]
    ax.set_axisbelow(True)
    ax.set_title("High water caught before it came")
    ax.set_xticks(DAYS)
    ax.set_xlabel("Days ahead")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, ncols=3, loc="upper right")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.text(0.015, 0.015, f"{test['events']['day1']['forecaster_30']['events']:,} to {test['events']['day7']['forecaster_30']['events']:,} high-water days, {test['first_day'][:4]} to {test['last_day'][:4]}, with measured weather. "
                f"This model's warnings were false {false[0]:.0%} of the time one day ahead, {false[6]:.0%} seven days ahead.", color=SOFT, fontsize=9.5)
    figure.savefig(OUT / "high_water.png", bbox_inches="tight")


def flood_chance(overflow: dict) -> None:
    figure, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1.5, ls=(0, (4, 4)))
    ax.text(0.64, 0.70, "perfect", color=SOFT, rotation=31, ha="center", va="center")
    week = overflow["periods"]["test"]["week"]
    said, was, cases = np.array(week["reliability"]).T
    ax.plot(said, was, color=BLUE, lw=3, marker="o", ms=8, mec="white", mew=1.5)
    for x, y, n in zip(said, was, cases):
        if x > 0.12:
            ax.annotate(f"{n:,.0f} weeks", (x, y), (8, -14) if x < 0.9 else (-2, -18), textcoords="offset points", color=SOFT, fontsize=9)
    ax.set_title("When it says a flood is likely, does one come?")
    ax.set_xlabel("Chance of flooding this week, as forecast")
    ax.set_ylabel("Weeks in which it did flood")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    test = overflow["periods"]["test"]
    figure.text(0.015, 0.015, f"{week['cases']:,} weeks on {overflow['rivers']} rivers, {test['first_day'][:4]} to {test['last_day'][:4]}, {week['floods']:,} with a flood. Measured weather.",
                color=SOFT, fontsize=9.5)
    figure.savefig(OUT / "flood_chance.png", bbox_inches="tight")


def main() -> None:
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    test, archive = (json.loads((ROOT / "results" / f"{n}.json").read_text()) for n in ("test", "archive"))
    accuracy(test)
    real_forecasts(archive)
    high_water(test)
    flood_chance(json.loads((ROOT / "results" / "overflow.json").read_text()))
    print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
