"""Keep every forecast made here and score it once the days have passed.

history/<issue day>.json holds the first forecast of each day, untouched afterwards; record.json
says how those forecasts turned out. Nothing is scored that was not written down beforehand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 7


def keep(folder: Path, issued: pd.Timestamp, generated: str, forecasts: dict[str, list], days: int = 119) -> None:
    """forecasts: gauge -> seven [low, middle, high] in ft3/s. Forecasts older than `days` are dropped."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{issued.date()}.json"
    if not file.exists():
        part = file.with_suffix(".part")
        part.write_text(json.dumps({"generated": generated, "rivers": forecasts}, separators=(",", ":")))
        part.replace(file)
    for old in folder.glob("????-??-??.json"):
        if pd.Timestamp(old.stem) < issued - pd.Timedelta(days=days):
            old.unlink()


def score(folder: Path, flows: dict[str, pd.Series]) -> dict:
    """How the kept forecasts turned out. flows: gauge -> measured daily flow in ft3/s, by day."""
    rows = []
    for file in sorted(folder.glob("????-??-??.json")):
        try:
            rivers = json.loads(file.read_text())["rivers"]
        except (ValueError, KeyError):
            continue
        for gauge, table in rivers.items():
            if gauge in flows:
                issued = pd.Timestamp(file.stem)
                seen = flows[gauge].reindex(pd.date_range(issued + pd.Timedelta(days=1), periods=HORIZON)).to_numpy(float)
                for ahead, ((low, middle, high), was) in enumerate(zip(table, seen)):
                    if np.isfinite(was):
                        rows.append((file.stem, gauge, ahead, abs(middle - was) / max(was, 0.5), low <= was <= high))
    table = pd.DataFrame(rows, columns=["issued", "gauge", "ahead", "error", "inside"])

    def sums(part: pd.DataFrame) -> dict | None:
        return None if part.empty else {"cases": len(part), "error": round(float(part["error"].median()), 4),
                                        "inside": round(float(part["inside"].mean()), 4)}

    return {"kept": len(list(folder.glob("????-??-??.json"))), "first": min(table["issued"], default=None), "last": max(table["issued"], default=None),
            "days": [sums(table[table["ahead"] == k]) for k in range(HORIZON)],
            "rivers": {g: sums(part) for g, part in table[table["ahead"] == 0].groupby("gauge")}}
