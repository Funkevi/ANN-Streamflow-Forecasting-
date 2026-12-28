"""Fetch the raw data for every gauge: catchment outline, river flow, weather.

    python -m streamflow.download            # about 400 MB, 30 to 60 minutes the first time

Safe to stop and start again: finished files are kept, half files are not.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .paths import CACHE
from .select_gauges import TABLE
from .sources import basin, gridmet, usgs

START = "1980-01-01"
FIRST_DAY = 365  # 1980-01-01 in gridMET's count
FLOW_WORKERS = 6
WEATHER_WORKERS = 2  # one shared university server; six at once made it refuse connections


def gauges() -> pd.DataFrame:
    return pd.read_csv(TABLE, dtype={"gauge": str}).set_index("gauge")


def last_day() -> tuple[int, str]:
    """The data end is fixed at the first run, so that every file covers the same days."""
    stamp = CACHE / "span.json"
    if not stamp.exists():
        day = min(gridmet.days_available(v[0]) for v in gridmet.VARIABLES.values()) - 1
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps({"last_day": day}))
    day = json.loads(stamp.read_text())["last_day"]
    return day, str((gridmet.ORIGIN + pd.Timedelta(days=day)).date())


def fetch(gauge: str, name: str, day: int, end: str) -> None:
    if name == "flow":
        usgs.daily_flow(gauge, START, end, CACHE / "flow" / f"{gauge}.csv")
    else:
        win = gridmet.window(basin.outline(gauge, CACHE / "basin" / f"{gauge}.json"))
        gridmet.series(win, name, FIRST_DAY, day, CACHE / "weather" / f"{gauge}_{name}.dods")


def main() -> int:
    day, end = last_day()
    table = gauges()
    for gauge in table.index:  # outlines first, one at a time: every weather job needs one
        basin.outline(gauge, CACHE / "basin" / f"{gauge}.json")
    jobs = [(g, n) for n in ("flow", *gridmet.VARIABLES) for g in table.index]
    began, failed = time.time(), []
    with ThreadPoolExecutor(FLOW_WORKERS) as flow, ThreadPoolExecutor(WEATHER_WORKERS) as weather:
        waiting = {(flow if n == "flow" else weather).submit(fetch, g, n, day, end): (g, n) for g, n in jobs}
        for done, job in enumerate(as_completed(waiting), 1):
            if job.exception():
                failed.append(waiting[job])
                print("failed", *waiting[job], job.exception(), flush=True)
            if done % 20 == 0:
                print(f"{done}/{len(jobs)}  {time.time() - began:.0f}s", flush=True)
    print(f"data to {end}; {len(failed)} failed" + ("; run again to retry" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
