# The first version

This folder is the project as it was first published in January 2026 ([its own README](OVERVIEW.md)): one river (Fish River, Maine), ten years of data,
a small ANN and a small LSTM that predict the next day's flow. It follows
[Xiao and You's Stanford report](references/Report11.pdf). Run the notebook from inside this folder.

[`app/`](app) is a small Windows program that replays this version's test years, one day at a time. It is published as
[release v1.0.0](https://github.com/Funkevi/ANN-Streamflow-Forecasting-/releases/tag/v1.0.0).

Both networks were rebuilt for all 120 rivers and seven days ahead in
[`streamflow/baselines.py`](../streamflow/baselines.py), so the new model could be compared with them fairly.
The comparison is in the [main README](../README.md#proof).

Two things worth knowing about the original results:

- `requirements.txt` is missing TensorFlow and Matplotlib, which the notebook needs, and the file is saved as UTF-16.
- The test set was also used as validation data during training, and there was no simple baseline to compare with.
  [`tools/audit_original.py`](../tools/audit_original.py) adds two, scored on the same 701 test days:

| Root mean squared error, ft³/s | All days | Ordinary days | Peak days |
|---|---:|---:|---:|
| Tomorrow is like today | 331 | 125 | 972 |
| Linear regression on five days | 292 | **95** | 872 |
| Original ANN (saved weights) | 281 | 112 | 817 |
| Original LSTM (from the notebook) | **264** | 140 | **716** |

So both networks did learn something, mostly about peaks, but on ordinary days a linear regression was closer.
