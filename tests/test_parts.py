"""The pieces: weather features, sources, names, scores. Fast and offline."""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from streamflow import features, forecast, infer, track
from streamflow.names import split_name
from streamflow.sources import gridmet, http, nws, openmeteo, usgs

RECORDED = Path(__file__).parent / "recorded"


def some_weather(days=500, seed=0):
    draw = np.random.default_rng(seed)
    season = 12 * np.sin(np.arange(days) / 58)
    tmax = season + draw.normal(6, 5, days)
    return draw.gamma(0.4, 8, days), tmax, tmax - draw.uniform(3, 14, days), 1 + np.arange(days) % 365


# ---- features ----

def test_water_is_neither_made_nor_lost():
    rain, tmax, tmin, _ = some_weather()
    liquid, melt, pack, _ = features.water(rain, (tmax + tmin) / 2)
    assert (liquid.sum() + melt.sum() + pack[-1]) == pytest.approx(rain.sum())
    assert (pack >= 0).all() and pack.max() > 1


def test_starting_midway_gives_the_same_features():
    rain, tmax, tmin, day = some_weather()
    whole, states = features.weather_features(rain, tmax, tmin, day, 45.0)
    cut = 300
    rest, _ = features.weather_features(rain[cut:], tmax[cut:], tmin[cut:], day[cut:], 45.0, *states[cut - 1])
    np.testing.assert_allclose(rest, whole[cut:], atol=1e-6)


def test_many_rivers_at_once_match_one_at_a_time():
    parts = [some_weather(200, seed) for seed in range(3)]
    rain, tmax, tmin = (np.stack([p[k] for p in parts]) for k in range(3))
    together, _ = features.weather_features(rain, tmax, tmin, parts[0][3], np.array([[30.0], [40.0], [48.0]]))
    for i, latitude in enumerate((30.0, 40.0, 48.0)):
        alone, _ = features.weather_features(*parts[i], latitude)
        np.testing.assert_allclose(together[i], alone, atol=1e-6)


def test_flow_scaling_round_trip_with_dry_days():
    flow = np.array([0, 0, 0.02, 1.5, 40, np.nan, 3])
    scale = features.flow_scale(flow)
    back = features.from_z(features.to_z(flow, scale), scale)
    np.testing.assert_allclose(back, flow, atol=1e-9)


# ---- sources ----

def test_usgs_ice_days_are_missing_not_zero():
    table = usgs.parse_daily((RECORDED / "usgs_daily.csv").read_bytes())
    assert table.index.is_monotonic_increasing and table.index.is_unique
    assert not (table["flow"] <= 0).any()
    assert table["flow"].isna().any(), "the recorded month has iced-over days"


def test_usgs_handles_an_empty_answer():
    assert usgs.parse_daily(b"").empty


def test_nws_flood_flows():
    record = json.loads((RECORDED / "nws_gauge.json").read_text(encoding="utf-8"))
    flows = nws.flood_flows(record)
    assert flows == {"action": 12612.0, "minor": 13892.0, "moderate": 16586.0}  # major has no flow
    record["flood"]["categories"]["minor"]["flow"] = 100
    assert nws.flood_flows(record) == {}, "levels out of order are a source error"
    assert nws.flood_flows(None) == {}


def test_gridmet_decoding_and_missing_values():
    stored = [[10, 32767], [25, 5]]
    raw = b"Dataset {...}\nData:\n" + struct.pack(">II", 4, 4) + b"".join(struct.pack(">I", v) for r in stored for v in r)
    cells = gridmet.decode(raw, (1, 2))
    assert cells.shape == (2, 2) and np.isnan(cells[0, 1]) and cells[1, 0] == 25
    with pytest.raises(gridmet.SourceError):
        gridmet.decode(b"<html>busy</html>", (1, 2))


@pytest.mark.parametrize("size", [0.01, 0.2, 1.5])
def test_gridmet_window_covers_the_catchment(size):
    win = gridmet.window(box(-100, 40, -100 + size, 40 + size))
    rows, columns = win.shape
    assert 1 <= rows <= 4 and 1 <= columns <= 4 and len(win.weights) == rows * columns
    assert sum(win.weights) == pytest.approx(1)
    lat = gridmet.NORTH - gridmet.STEP * np.arange(win.row[0], win.row[2] + 1, win.row[1])
    assert lat.min() > 40 - 0.05 and lat.max() < 40 + size + 0.05


def test_forecast_hours_become_days():
    hours = pd.date_range("2026-01-01", periods=72, freq="h")
    table = pd.DataFrame({"precipitation": 1.0, "temperature_2m": np.arange(72.0)}, index=hours)
    days = openmeteo._daily(table, "precipitation", "temperature_2m")
    assert days["rain"].iloc[1] == 24 and days["tmax"].iloc[0] == 23 and days["tmin"].iloc[2] == 48
    table.iloc[30:40] = np.nan
    assert openmeteo._daily(table, "precipitation", "temperature_2m").iloc[1].isna().all()


@pytest.mark.parametrize("raw, state, expected", [
    ("SANTA CRUZ C NR SANTA YNEZ CA", "California", ("Santa Cruz Creek", "near Santa Ynez, California")),
    ("Fish River near Fort Kent, Maine", "Maine", ("Fish River", "near Fort Kent, Maine")),
    ("MERCED R A HAPPY ISLES BRIDGE NR YOSEMITE CA", "California", ("Merced River", "at Happy Isles Bridge, near Yosemite, California")),
    ("SOUTH LOUP R AT ST. MICHAEL, NEBR.", "Nebraska", ("South Loup River", "at St. Michael, Nebraska")),
])
def test_station_names(raw, state, expected):
    assert split_name(raw, state) == expected


# ---- probabilities ----

def test_chance_above_is_a_proper_probability():
    q = np.array([[-3, -1.6, -1.3, -0.7, 0, 0.7, 1.3, 1.6, 3.0]])
    levels = np.linspace(-6, 6, 200)
    chance = np.array([infer.chance_above(q, level)[0] for level in levels])
    assert (np.diff(chance) <= 1e-12).all() and 0 < chance.min() and chance.max() < 1
    assert infer.chance_above(q, 0)[0] == pytest.approx(0.5)
    assert infer.chance_above(q, 1.6)[0] == pytest.approx(0.05)


def test_archived_rain_is_restored_only_where_it_was_cut():
    when = pd.date_range("2026-07-10", "2026-08-10", freq="h")  # twelve hours behind UTC
    rain = pd.DataFrame(1.0, index=when, columns=range(openmeteo.LEADS))
    fixed = openmeteo.restore_rain(rain)
    assert (rain == 1).all().all() and (fixed[range(5)] == 1).all().all()
    early = fixed.loc["2026-07-12"]
    assert (early[5][early.index.hour % 6 == 0] == 1).all()  # exactly 120 hours ahead, never cut
    assert (early[5][early.index.hour % 6 != 0] == 3).all() and (early[[6, 7]] == 3).all().all()
    assert (fixed.loc["2026-07-23":] == 1).all().all()  # issued after the repair
    # Issued at 12:00 UTC on the 14th, five days and one hour ahead; then six hours of runs later.
    assert fixed.loc["2026-07-19 01:00", 5] == 3 and fixed.loc["2026-07-19 13:00", 5] == 1


def test_archived_hours_become_days():
    when = pd.date_range("2026-08-01", periods=48, freq="h")
    hourly = {"precipitation": pd.DataFrame({d: np.full(48, 0.5) for d in range(8)}, index=when),
              "temperature_2m": pd.DataFrame({d: np.arange(48.0) + d for d in range(8)}, index=when)}
    days = openmeteo.archived_days(hourly)
    assert days.shape == (2, 8, 3)
    assert days[0, 3].tolist() == [12.0, 26.0, 3.0]  # half a millimetre an hour; high and low of the first day


def test_flood_chance_counts_the_peak_of_the_day_and_the_whole_week():
    z = np.sort(np.random.default_rng(1).normal(0, 1, (4, 7, 9)), axis=2)
    river, scale = {"level": 60.0, "ratios": [1.0] * 5}, (0.1, 1.0, 1.0)
    calm = infer.flood_daily(z, river, scale, 10.0)
    flashy = infer.flood_daily(z, {**river, "ratios": [1.5, 2, 2.5, 3, 4]}, scale, 10.0)
    assert (flashy > calm).all(), "a river that peaks far above its daily average floods more easily"
    day, week = infer.flood_tuned(calm, {"day": [0, 1], "week": [0, 0, 1]})
    assert day == pytest.approx(calm, abs=2e-6) and week == pytest.approx(1 - np.prod(1 - calm, 1), abs=2e-6)
    _, floor = infer.flood_tuned(calm, {"day": [0, 1], "week": [-9, 1, 0]})
    assert (floor >= calm.max(1) - 1e-12).all()


def test_highest_reading_of_each_local_day(monkeypatch):
    times = pd.date_range("2020-01-01 05:00", periods=192, freq="15min", tz="UTC")
    table = pd.DataFrame({"monitoring_location_id": "USGS-1", "time": times.astype(str), "value": np.arange(192.0)})
    table.loc[3, "time"] = "2020-01-01 05:45:00.026038+00:00"  # some gauges report fractions of a second
    monkeypatch.setattr(usgs, "get", lambda *a, **k: type("Reply", (), {"content": table.to_csv(index=False).encode()}))
    first, second = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")
    both, late, other = usgs.highest_by_day([("1", first, second, -5), ("1", second, second, -5), ("2", first, second, -5)])
    assert both.tolist() == [95, 191] and late.tolist() == [191] and other.empty


def test_a_used_up_hourly_limit_is_not_hammered(monkeypatch):
    calls = []
    reply = type("Reply", (), {"ok": False, "status_code": 429, "headers": {"Retry-After": "1037"}})
    session = type("Session", (), {"request": lambda self, *a, **k: calls.append(a) or reply})
    monkeypatch.setattr(http, "_session", session)
    with pytest.raises(http.SourceError) as caught:
        http.get("https://example.test/")
    assert len(calls) == 1 and caught.value.wait == 1037


def test_a_river_already_over_its_level_is_certain():
    issued, now = pd.Timestamp("2026-12-27"), {"flow": 130.0, "time": "2026-12-28T19:45:00+00:00"}
    assert forecast.flooding_since(now, 121, issued, -78) == 0
    assert forecast.flooding_since({**now, "time": "2026-12-29T03:00:00+00:00"}, 121, issued, -78) == 0  # still the 28th there
    assert forecast.flooding_since(now, 131, issued, -78) is None and forecast.flooding_since(None, 1, issued, -78) is None
    assert forecast.flooding_since({**now, "time": "2026-12-28T02:00:00+00:00"}, 121, issued, -78) is None  # before the forecast


def test_kept_forecasts_are_scored_and_never_rewritten(tmp_path):
    issued, week = pd.Timestamp("2026-12-01"), [[80, 100, 130]] * 7
    track.keep(tmp_path, issued, "first", {"1": week})
    track.keep(tmp_path, issued, "second", {"1": [[0, 0, 0]] * 7})
    assert json.loads((tmp_path / "2026-12-01.json").read_text()) == {"generated": "first", "rivers": {"1": week}}
    flows = {"1": pd.Series([500.0, 80.0, 200.0, np.nan], pd.date_range(issued, periods=4))}  # the issue day itself is not a forecast
    record = track.score(tmp_path, flows)
    assert record["days"][:2] == [{"cases": 1, "error": 0.25, "inside": 1.0}, {"cases": 1, "error": 0.5, "inside": 0.0}]
    assert record["days"][2:] == [None] * 5 and record["rivers"] == {"1": record["days"][0]}
    track.keep(tmp_path, issued + pd.Timedelta(days=200), "later", {"1": week})
    assert [f.stem for f in tmp_path.glob("*.json")] == ["2027-06-19"] and track.score(tmp_path, flows)["days"] == [None] * 7
