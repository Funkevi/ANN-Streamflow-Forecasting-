"""Fetch two years of archived weather forecasts for 80 of the rivers.

    python -m streamflow.download_forecasts      # about two hours, to respect the hourly limit
    python -m streamflow.download_forecasts 26   # only that many more rivers, to respect the daily one

These are real forecasts as they stood one to seven days ahead, mistakes included.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from .download import gauges
from .paths import CACHE
from .sources import basin, openmeteo

START, END = "2024-09-28", "2026-10-02"
RIVERS = 80
PAUSE = 68  # seconds from one river to the next; each costs about 85 of the free calls: 5,000 an hour, 10,000 a day
FOLDER = CACHE / "forecasts_hourly"


def chosen() -> np.ndarray:
    """Positions of the 80 rivers: evenly spaced through the 120."""
    return np.round(np.linspace(0, len(gauges()) - 1, RIVERS)).astype(int)


def centre(gauge: str) -> tuple[float, float]:
    point = basin.outline(gauge, CACHE / "basin" / f"{gauge}.json").representative_point()
    return point.y, point.x


def main() -> None:
    names = gauges().index[chosen()]
    waiting = [g for g in names if not (FOLDER / f"{g}.npz").exists()]
    most = int(sys.argv[1]) if len(sys.argv) > 1 else len(waiting)
    # Every third river first, so that a part of the download still covers the whole country.
    for i, gauge in enumerate(sorted(waiting, key=lambda g: list(names).index(g) % 3)[:most], 1):
        began = time.monotonic()
        hourly = openmeteo.archived(*centre(gauge), START, END, FOLDER / f"{gauge}.npz")
        print(f"{i}/{min(most, len(waiting))} {gauge} missing {hourly['precipitation'].isna().mean().mean():.1%}", flush=True)
        if i < min(most, len(waiting)):
            time.sleep(max(0.0, began + PAUSE - time.monotonic()))


if __name__ == "__main__":
    main()
