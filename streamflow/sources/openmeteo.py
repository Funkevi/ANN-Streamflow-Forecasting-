"""Weather forecasts from Open-Meteo: today's, and archived ones exactly as they were issued.

Days are cut at 12:00 UTC because gridMET's are. Its files say midnight Mountain time, but against
hourly data from eight rivers over two years a 12:00 UTC start fits best for rain, highs and lows
alike: daily rain correlates 0.71, against 0.64 with a day that starts at midnight Mountain time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .http import get

FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVED = "https://previous-runs-api.open-meteo.com/v1/forecast"
ZONE = "Etc/GMT+12"  # the POSIX sign: twelve hours behind UTC, so the date changes at 12:00 UTC
LEADS = 8

# A fault in the archive, not in the weather model: until the runs of 15 July 2026, hourly rain
# more than 120 hours ahead was stored at a third of its amount. The live service never had it.
RAIN_REPAIRED = pd.Timestamp("2026-07-15")


def _daily(hourly: pd.DataFrame, rain: str, temperature: str) -> pd.DataFrame:
    """Hourly columns -> daily rain, tmax, tmin; a day with missing hours is missing."""
    day = hourly.index.floor("D")
    whole = lambda column: hourly[column].groupby(day)  # noqa: E731
    enough = (whole(rain).count() >= 22) & (whole(temperature).count() >= 22)
    # Open-Meteo stamps rain at the end of its hour, so the midnight value belongs to the day before.
    shifted = hourly[rain].groupby((hourly.index - pd.Timedelta(hours=1)).floor("D")).sum(min_count=20)
    table = pd.DataFrame({"rain": shifted.reindex(enough.index), "tmax": whole(temperature).max(),
                          "tmin": whole(temperature).min()})
    return table.where(enough)


def current(places: list[tuple[float, float]], past_days: int = 5, horizon: int = 9) -> list[pd.DataFrame]:
    """Recent and coming daily weather for up to 100 places in one request."""
    reply = get(FORECAST, {
        "latitude": ",".join(f"{lat:.4f}" for lat, _ in places),
        "longitude": ",".join(f"{lon:.4f}" for _, lon in places),
        "hourly": "precipitation,temperature_2m", "past_days": past_days, "forecast_days": horizon,
        "timezone": ZONE,
    }).json()
    tables = []
    for place in reply if isinstance(reply, list) else [reply]:
        hourly = pd.DataFrame(place["hourly"])
        hourly.index = pd.to_datetime(hourly.pop("time"))
        tables.append(_daily(hourly.astype(float), "precipitation", "temperature_2m").dropna())
    return tables


def archived(lat: float, lon: float, start: str, end: str, cache: Path) -> dict[str, pd.DataFrame]:
    """Hourly rain and temperature as forecast 0 to 7 days before, one column per day ahead."""
    names = {v: [f"{v}{'' if d == 0 else f'_previous_day{d}'}" for d in range(LEADS)]
             for v in ("precipitation", "temperature_2m")}
    if not cache.exists():
        reply = get(ARCHIVED, {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "hourly": ",".join(sum(names.values(), [])),
                               "start_date": start, "end_date": end, "timezone": ZONE}, timeout=120).json()["hourly"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_suffix(".part")
        with part.open("wb") as file:
            np.savez_compressed(file, time=np.array(reply["time"], "datetime64[h]"),
                                **{v: np.array([reply[n] for n in names[v]], np.float32).T for v in names})
        part.replace(cache)
    with np.load(cache) as saved:
        when = pd.DatetimeIndex(saved["time"])
        return {v: pd.DataFrame(saved[v].astype(float), index=when) for v in names}


def restore_rain(rain: pd.DataFrame) -> pd.DataFrame:
    """Undo the archive's fault. Rain is stamped at the end of its hour and runs start every six hours."""
    rain = rain.copy()
    for ahead in range(5, LEADS):
        lead = ahead * 24 + rain.index.hour % 6
        issued = rain.index - pd.to_timedelta(lead, unit="h")
        rain.loc[(lead > 120) & (issued < RAIN_REPAIRED - pd.Timedelta(hours=12)), ahead] *= 3
    return rain


def archived_days(hourly: dict[str, pd.DataFrame]) -> np.ndarray:
    """(valid day, 8, 3): rain, tmax, tmin for each day as forecast 0 to 7 days before it."""
    rain, temperature = restore_rain(hourly["precipitation"]), hourly["temperature_2m"]
    cube = [_daily(pd.DataFrame({"rain": rain[d], "temperature": temperature[d]}), "rain", "temperature") for d in range(LEADS)]
    return np.stack([table.to_numpy(np.float32) for table in cube], 1)
