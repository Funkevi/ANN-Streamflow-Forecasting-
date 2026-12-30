<p align="center">
  <img src="web/icon.svg" width="72" alt="">
</p>
<h1 align="center">Streamflow</h1>
<p align="center">
  <b>What 120 American rivers will do in the next seven days.</b><br>
  A neural network trained on 29 years of real river records and checked on 11 years it never saw.
</p>
<p align="center">
  <a href="https://funkevi.github.io/ANN-Streamflow-Forecasting-/"><b>Open the live website</b></a> · <a href="#run-it">Run it</a> · <a href="#proof">Proof</a> · <a href="#how-it-works">How it works</a> · <a href="#limits">Limits</a>
</p>

![Map of the United States with an arrow on each river showing whether its water is rising or decreasing this week](docs/img/map.png)

Streamflow reads the latest river gauges, the measured weather and the weather forecast, and gives **a number for each of the
next seven days** on every river, with a range and the chance that the river floods. It runs in your browser or on your own computer. There is no account,
no API key and no paid service.

| | |
|---|---|
| ![One river's page: a plain sentence, the seven-day table and a map](docs/img/river.png) | ![Sliders that change the weather, with the forecast redrawn](docs/img/what_if.png) |
| **Seven days, day by day.** Predicted flow, a 9-in-10 range, high-water and flood chances, the weather behind them, and the official NWS forecast on the same chart where there is one. | **What if it rains more?** Add a storm, take the rain away or bring a thaw. The network runs inside the browser and answers at once. |
| ![A past flood replayed day by day](docs/img/replay.png) | ![Forecast for the Brahmaputra at Guwahati](docs/img/world.png) |
| **Replay a real flood.** Step through each river's biggest recent floods and see what the model said before they came. | **Anywhere on Earth.** Type any town to see the river near it for 30 days. These numbers come from GloFAS, the Copernicus flood model, not from this one, and are labelled that way. |
| ![River flow, rain and the forecast with its range, next to the official forecast](docs/img/forecast_chart.png) | ![The app's own page of test results](docs/img/accuracy_page.png) |
| **Next to the official forecast.** This model is blue, the National Weather Service orange. They do not always agree: on 29 December 2026 the official forecast for the Narraguagus River was well above this one. | **It shows its own track record.** The app has a page with every test below, and each river's page has that river's scores. |

**For floods** the home page ranks the rivers most at risk, day by day. Flood alerts put a message on your screen when a river passes the
chance you choose; the app looks for new data every six hours while it is open. It also **writes down its first forecast of every day** and
later shows how those turned out, on its accuracy page.

![The rivers most at risk of flooding, with a chance for each of the seven days](docs/img/flood_risk.png)

There is also a watchlist, search, US and metric units, light and dark themes, a phone layout, CSV download, and a view of where
each river's water comes from this week: new rain, melting snow, or what was already there.

## Run it

**Nothing to install:** open the [live website](https://funkevi.github.io/ANN-Streamflow-Forecasting-/) on a computer or phone. GitHub makes a new forecast for it once a day.
The program below looks for new data every six hours while it is open, and has an **Update now** button.

**Windows, nothing to install:** download
[`streamflow.exe`](https://github.com/Funkevi/ANN-Streamflow-Forecasting-/releases/download/v2.1.1/streamflow.exe) (40 MB) and double-click it.
It is not code-signed, so Windows may warn the first time: choose *More info*, then *Run anyway*.

**With [Python 3.11 or newer](https://www.python.org/downloads/):** on Windows, download the project and double-click `start.bat`. On any system:

```bash
git clone https://github.com/Funkevi/ANN-Streamflow-Forecasting-.git
cd ANN-Streamflow-Forecasting-
python -m pip install -r requirements.txt
python -m streamflow
```

There is nothing to train: the finished model is in the repository. The app opens at <http://localhost:8850> and makes a fresh forecast, which takes about a minute. It then works from the saved
one until you press **Update now**.

In the terminal:

```bash
python -m streamflow forecast          # fetch new data and forecast every river
python -m streamflow river 02051500    # print one river
```

```text
Meherrin River near Lawrenceville, Virginia  (USGS 02051500)
day          flow, ft3/s         9 in 10 range    chance of flooding
Mon 28 Dec         4,586         860 to 11,510                  100%
Tue 29 Dec         5,703       1,544 to 14,970                   60%
Wed 30 Dec         3,290          952 to 8,493                   28%
Thu 31 Dec         1,339          554 to 3,137                    2%
Fri 01 Jan           727          418 to 1,489                    0%
Sat 02 Jan           541          364 to 1,006                    0%
Sun 03 Jan           457            316 to 854                    0%
Chance of flooding at any time this week: 100%
```

## Proof

Every number here comes from [`results/`](results), written by [`streamflow/evaluate.py`](streamflow/evaluate.py), and all the
data is real: USGS gauges, gridMET weather and archived weather forecasts.

### The error is lower than the original networks'

The first version of this project trained a small ANN and a small LSTM for one river, one day ahead. Both were rebuilt for all
120 rivers and seven days, trained on the same 29 years, and scored on the same 437,640 forecasts from October 2014 to September 2024.

![Error and skill by days ahead for five methods](docs/img/accuracy.png)

| Typical error, share of average flow | 1 day | 3 days | 7 days | Skill (NSE), 1 day | 3 days | 7 days |
|---|---:|---:|---:|---:|---:|---:|
| **This model** | **14%** | **20%** | **24%** | **0.88** | **0.84** | **0.83** |
| Linear regression, one per river | 22% | 32% | 39% | 0.71 | 0.28 | −0.07 |
| Original LSTM | 25% | 53% | 66% | 0.83 | 0.30 | 0.13 |
| Original ANN | 34% | 56% | 71% | 0.78 | 0.29 | 0.13 |
| Tomorrow is like today | 33% | 63% | 78% | 0.55 | −0.15 | −0.39 |
| The usual flow for the date | 67% | 67% | 67% | 0.02 | 0.02 | 0.01 |

Both columns are the median over the 120 rivers. NSE is the usual score in hydrology: 1 is perfect, 0 is no better than always guessing the average.

- The error is **44% lower than the original LSTM one day ahead and 62% lower three days ahead**. It is the best of all six methods on 85% of
  the rivers at one day and on 98% at three.
- **Part of that comes from the weather.** This model and the regression are told the coming week's weather, which the original networks were
  not built to use. That is why the regression is in the table: with the same weather, its error is still half as large again.
- One day ahead, where weather matters least, the original LSTM is a fair rival: skill 0.83 against 0.88.
- One row per river is in [`results/test_rivers.csv`](results/test_rivers.csv).

### It holds up on real weather forecasts

The test above uses the weather that was measured, which nobody has in advance. So the model was also scored with the weather
forecasts **exactly as they were issued**, one to seven days ahead, from October 2025 to September 2026.
This is what to expect from the live app.

![Error with real forecasts, and stated against actual frequency](docs/img/real_forecasts.png)

| Typical error on real weather forecasts | 1 day | 3 days | 7 days |
|---|---:|---:|---:|
| **This model** | **19%** | **32%** | **45%** |
| This model before practising on real forecasts | 22% | 37% | 52% |
| Linear regression, same forecasts | 23% | 41% | 53% |
| Tomorrow is like today | 26% | 54% | 67% |
| Original LSTM | 30% | 60% | 77% |
| *This model, had the weather forecasts been perfect* | 13% | 19% | 23% |

- It covers 80 of the 120 rivers and 28,720 forecasts.
- **These errors are higher than version 2.0.0 reported** (13%, 26% and 40%). That test had only 26 rivers, and the 54 added since are harder:
  nearly every method does worse on them. Practising on 80 rivers instead of 26 did not lower the error either. On the same 80 rivers the older
  model scores 19%, 30% and 44%, so the two are about level.
- The gap to the last row is the weather forecast's error, not the river model's. By day 7 it is about half of the total.
- **The ranges are honest.** The 90% range held 91% to 92% of days.

Two faults in the weather data turned up on the way, and both are corrected in [`openmeteo.py`](streamflow/sources/openmeteo.py):

- The archive stored rain more than 120 hours ahead at **a third of its amount** until July 2026. Putting it back made this model's
  error at day 7 go up, from 39% to 40% on the first 26 rivers tested. The live forecasts never had this fault.
- gridMET's days are documented as starting at midnight Mountain time. Compared hour by hour with eight rivers' weather, they start at **12:00 UTC**,
  five hours later. Cutting forecast days the same way raised the match between forecast and measured rain from 0.70 to 0.73 one day ahead.

### It works on rivers it has never seen

The network was trained again with 20 of the rivers left out, then asked to forecast those 20 for the ten test years.

| Skill (NSE), median of the 20 rivers | 1 day | 3 days | 7 days |
|---|---:|---:|---:|
| Never trained on them | 0.81 | 0.76 | 0.76 |
| Trained on them | 0.88 | 0.84 | 0.81 |
| Original LSTM, trained on each of them | 0.79 | 0.24 | 0.15 |

It needs a record of the river's flow to start from, but no training on it. Its ranges are too narrow there: the 90% range held
88% of days at one day ahead and 82% at seven.

### It gives the chance of a flood

![How often a flood came, against the chance the model gave](docs/img/flood_chance.png)

Each river gets a chance of flooding for every day and for the whole week. A flood is any moment at or above the river's overflow level.
That is the National Weather Service's minor-flood flow on 48 rivers. The other 72 have none, so it is **estimated** as the peak the
river reaches about every second year, and the app says so.

A day's peak can stand far above its average, so the chance allows for how much higher each river's own past floods peaked. It was
tuned on 2010 to 2014 and checked against 15-minute gauge readings and yearly flood records, only when the river was not already flooding.

| Tested with | Weeks | With a flood | Caught at a 30% chance | False warnings | Skill |
|---|---:|---:|---:|---:|---:|
| Measured weather, 2014 to 2024, 120 rivers | 215,291 | 3,316 | 72% | 43% | 0.49 |
| Same, had it used the day's average flow | 215,291 | 3,316 | 48% | 21% | 0.43 |
| **Real weather forecasts, 2025 to 2026, 80 rivers** | 28,034 | 235 | **24%** | **49%** | **0.15** |

Skill is 1 for perfect and 0 for knowing only how often each river floods. **Expect the last row from the live app:** it misses most
floods at the 30% mark, because the rain forecast is often wrong about where and how hard it rains. On rivers with an official level its skill was only 0.08.
Adjusting the chance on real forecasts of 2024 to 2025 was tried and made it worse on other rivers in other months (skill 0.09 instead of 0.13), so it was left out.
The scores are in [`results/overflow.json`](results/overflow.json).

### It warns of high water

![Share of high-water days caught by each method](docs/img/high_water.png)

High water means the level a river reaches about once every two years, counted only when the river was still below it on the day of the forecast.
A warning is a chance of 30% or more.

| Days ahead | High-water days | This model caught | False warnings | Regression caught | False warnings | Original LSTM caught | False warnings |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,034 | 62% | 47% | 27% | 55% | 35% | 42% |
| 3 | 1,752 | 69% | 45% | 48% | 54% | 12% | 48% |
| 7 | 2,210 | 71% | 43% | 51% | 56% | 4% | 66% |

These are with measured weather. **With real weather forecasts, expect far fewer.** On the 32 to 72 high-water days in that
test the model caught 18% to 29%. The regression caught somewhat more, 25% to 38%, and beyond the first day with more false warnings.

## How it works

```mermaid
flowchart LR
  A["USGS gauges<br>river flow"] --> F
  B["gridMET<br>measured weather"] --> S["Snow and soil<br>bookkeeping"]
  C["Open-Meteo<br>weather forecast"] --> S
  S --> F["Encoder LSTM<br>last 120 days"]
  D["CAMELS<br>22 facts per river"] --> F
  F --> G["Decoder LSTM<br>next 7 days"]
  S --> G
  G --> H["9 quantiles per day<br>range and flood chance"]
```

- **One network for every river.** It learns from all 120 at once and is told what makes each one different: size, height,
  slope, soil, forest, how much of its rain falls as snow. The original trained one network per river.
- **It knows the coming weather.** An encoder reads the last 120 days, then a decoder steps through the forecast week.
- **It keeps track of snow and wet ground.** A small calculation turns rain and temperature into snowpack, melt,
  evaporation and a slow memory of how wet the season has been.
- **It gives a range, not only a number.** Nine quantiles per day, ordered by construction so they cannot cross, then stretched
  on rivers and months it had not practised on, so that a 90% range holds 90% of the days.
- **It has practised on imperfect forecasts.** After learning from measured weather it trains briefly on forecasts as they were
  issued, so it knows how far to trust day 6. Only the part that reads the coming weather may change, and only for a hundred small steps:
  a single year holds few storms, and longer practice made it learn them by heart.
- **It is small.** Three networks are averaged, and together they take 2.3 MB. Live forecasts need only NumPy, and the browser runs the same
  network in [plain JavaScript](web/model.js). A test checks that the two agree.

| Years | Used for |
|---|---|
| October 1981 to September 2010 | Training |
| October 2010 to September 2014 | Choosing settings |
| October 2014 to September 2024 | The main test. Never used for training or for choosing anything |
| October 2024 to September 2025 | Practising on real forecasts and setting the ranges |
| October 2025 to September 2026 | The test on real forecasts |

### What was tried to lower the error

The network was chosen on the 2010 to 2014 years only. Average over the seven days:

| | Typical error | Skill (NSE) |
|---|---:|---:|
| Tomorrow is like today | 61.4% | 0.006 |
| Linear regression, one per river | 29.5% | 0.700 |
| Network of 96 units, small weight on big flows | 21.5% | 0.829 |
| The same, large weight on big flows | 21.7% | 0.837 |
| 144 units, medium weight | 20.9% | 0.844 |
| 96 units, medium weight, faster learning | 20.6% | 0.844 |
| 128 units, medium weight, faster and longer learning | 20.1% | 0.846 |
| **Three of those averaged** | 19.8% | 0.854 |

The numbers are in [`results/choices.json`](results/choices.json). How long to practise on real forecasts was chosen inside the practice year.

## Limits

- Alerts work only while the app and its page are open. They do not replace official warnings.
- **This is not an official flood warning.** In the United States follow the [National Weather Service](https://water.noaa.gov/).
- It predicts each day's average flow. The flood chance allows for the higher peak within a day, but with real weather forecasts it still misses most floods.
- On 72 rivers the overflow level is an estimate, not a surveyed bank height.
- Beyond about three days it is only as good as the weather forecast: the typical error is 19% at one day and 45% at seven.
- Dry-country creeks that flow only after storms are the hardest. The lowest score is Prairie Dog Creek in Kansas, NSE 0.02 three days ahead.
- It does not know about dam operations, ice jams or burned land. The 120 rivers were chosen because people have altered them little.
- When a gauge stops reporting, often because of ice, the forecast runs on weather alone and the app says so.
- Flood replays from before October 2025 use the weather that was measured, so they look better than a live forecast would have.

## Rebuild everything

The model in the repository is ready to use. To make it again from the public data:

```bash
python -m pip install -r requirements-train.txt
python -m streamflow.download              # about 400 MB of river flow and weather
python -m streamflow.download_forecasts    # two years of archived forecasts; the free daily limit may spread it over two days
python -m streamflow.dataset
python -m streamflow.train --seed 1        # and again with --seed 2 and --seed 3
python -m streamflow.train --seed 1 --hold-out
python -m streamflow.adapt
python -m streamflow.evaluate ann && python -m streamflow.evaluate lstm
python -m streamflow.evaluate test && python -m streamflow.evaluate archive && python -m streamflow.evaluate unseen && python -m streamflow.evaluate choices
python -m streamflow.overflow              # tune and score the flood chance
python -m streamflow.profiles && python -m streamflow forecast --publish && python tools/figures.py
```

Training took about an hour per network, two at a time, on a laptop without a graphics card. `python -m pytest` runs the 44 tests.

## Publish a live site

[`daily.yml`](.github/workflows/daily.yml) makes a forecast every day and puts the app on [GitHub Pages](https://funkevi.github.io/ANN-Streamflow-Forecasting-/) for free. In your own copy,
turn it on by setting **Settings → Pages → Source** to *GitHub Actions* and adding the repository variable `PUBLISH_FORECAST` with the value `yes`.

## What is where

| Folder | |
|---|---|
| [`streamflow/`](streamflow) | Data sources, features, model, training, evaluation, live forecast, local server |
| [`web/`](web) | The app: plain HTML, CSS and JavaScript with no build step |
| [`models/`](models) | The trained networks and the recent state of each river |
| [`results/`](results) | Scores for every method and every river |
| [`tests/`](tests) | Tests, including one that reruns every published forecast in JavaScript |
| [`tools/`](tools) | The README charts and the audit of the first version |
| [`windows/`](windows) | Builds the app into one `streamflow.exe` that needs no Python |
| [`original/`](original) | The first version: the notebook, its results, and its own small Windows app ([v1.0.0](https://github.com/Funkevi/ANN-Streamflow-Forecasting-/releases/tag/v1.0.0)) |

## Data and credits

River flow: [U.S. Geological Survey](https://waterdata.usgs.gov/). Measured weather: [gridMET](https://www.climatologylab.org/gridmet.html)
(Abatzoglou, 2013). Weather forecasts, current and archived: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0). Flood levels and official
forecasts: [National Weather Service](https://water.noaa.gov/). River facts: [CAMELS](https://doi.org/10.5065/D6G73C3Q) (Addor and others,
2017; Newman and others, 2015). World rivers: [GloFAS](https://www.globalfloods.eu/), Copernicus Emergency Management Service, through Open-Meteo.
State outlines: [us-atlas](https://github.com/topojson/us-atlas). Typeface: [Figtree](https://github.com/erikdkennedy/figtree) (SIL Open Font License).

The first version followed Xiao and You, [*Application of Artificial Neural Network in Streamflow Forecasting*](original/references/Report11.pdf).
