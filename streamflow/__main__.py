"""python -m streamflow            open the app
python -m streamflow forecast   make today's forecast and exit
python -m streamflow river ID   print one river's forecast in the terminal"""

import argparse
import json


def show(gauge: str) -> None:
    from .paths import WEB, newest

    try:
        live = json.loads((newest() / "rivers" / f"{gauge}.json").read_text())
        river = json.loads((WEB / "data" / "rivers" / f"{gauge}.json").read_text())
    except OSError:
        raise SystemExit(f"No forecast for {gauge}. Run: python -m streamflow forecast") from None
    import pandas as pd

    print(f"{river['river']} {river['place']}  (USGS {gauge})")
    print(f"{'day':10s}{'flow, ft3/s':>14s}{'9 in 10 range':>22s}{'chance of flooding':>22s}")
    for i, q in enumerate(live["q"]):
        day = pd.Timestamp(live["issued"]) + pd.Timedelta(days=i + 1)
        print(f"{day:%a %d %b}{q[4]:>14,.0f}{f'{q[1]:,.0f} to {q[7]:,.0f}':>22s}{live['flood_chance'][i]:>22.0%}")
    print(f"Chance of flooding at any time this week: {live['flood_week']:.0%}")


def main() -> None:
    ask = argparse.ArgumentParser(prog="streamflow", description="Seven-day river forecasts")
    ask.add_argument("command", nargs="?", default="app", choices=("app", "forecast", "river"))
    ask.add_argument("gauge", nargs="?", help="USGS gauge number, for 'river'")
    ask.add_argument("--publish", action="store_true", help="with 'forecast': write it into web/ for a website")
    ask.add_argument("--port", type=int, default=8850)
    ask.add_argument("--no-open", action="store_true", help="do not open the browser")
    ask.add_argument("--no-refresh", action="store_true", help="do not fetch new data on start")
    given = ask.parse_args()
    if given.command == "app":
        from .server import serve

        serve(given.port, not given.no_open, not given.no_refresh)
    elif given.command == "forecast":
        from .forecast import main as forecast

        forecast(given.publish)
    elif not given.gauge:
        ask.error("river needs a USGS gauge number, for example: streamflow river 01013500")
    else:
        show(given.gauge)


if __name__ == "__main__":
    main()
