# 🌊 Streamflow Forecasting using Artificial Neural Networks

### **Project Title:** Application of Artificial Neural Network in Streamflow Forecasting

---

## 📄 Project Overview

This project implements and compares two neural network architectures—a Standard Feed-Forward Neural Network (ANN) and a Long Short-Term Memory (LSTM) network—for a daily streamflow forecasting task. The methodology is a replication of the procedure outlined in the reference study, "Application of Artificial Neural Network in Streamflow Forecasting."

The core objective is to model the non-linear relationship between historical precipitation and runoff to predict future streamflow, with a specific focus on evaluating model performance during extreme (peak flow) events.



---

## 🧩 Problem Statement

To replicate the comparative analysis from the reference study by developing and evaluating two distinct neural network models for rainfall-runoff forecasting. The models are tasked with predicting the current day's streamflow based on a sequence of historical precipitation and runoff data. The performance of the Standard ANN is directly compared against the LSTM to determine the more effective architecture for this time-series problem on the chosen dataset.

---

## ⚙️ Implementation Overview

- **Language:** Python
- **Environment:** Jupyter Notebook
- **Core Libraries:** `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `tensorflow`, `xarray`, `netCDF4`

#### **Workflow Steps:**

1.  **Data Sourcing & Processing:** The **CAMELS (Catchment Attributes and Meteorology for Large-sample Studies)** dataset was used. Helper scripts (`src/`) were executed to download the raw data and process it into a single, clean NetCDF file containing daily precipitation and streamflow for a single watershed over a 10-year period.
2.  **Feature Engineering:** The time series data was transformed into a supervised learning format. Input sequences of 30 days of historical data were created to predict the runoff on the 31st day.
3.  **Model Building:** Both a Standard ANN and an LSTM were built using TensorFlow/Keras, adhering to the optimal hyperparameters (hidden size, learning rate, activation functions) described in the reference study.
4.  **Training & Validation:** Both models were trained for 200 epochs using a chronological 80/20 train-test split.
5.  **Evaluation:** Model performance was primarily evaluated using the **Root Mean Squared Error (RMSE)**. A detailed analysis was conducted to compare the RMSE on "peak" vs. "non-peak" flow days, mirroring the evaluation strategy of the reference study.

---

## 📊 Results

Both models were scored on 701 days (31 January 2008 to 31 December 2009) that they never saw in training. The river is the Fish River near Fort Kent, Maine (USGS gauge 01013500). Errors are RMSE in cubic feet per second; lower is better.

| Forecast | All days | Normal days | Peak days (top 10%) |
|---|---|---|---|
| **LSTM** | **263.53** | 139.74 | **715.82** |
| **ANN** | 280.87 | **112.01** | 817.04 |
| Same as yesterday (no model) | 331.09 | 124.53 | 971.96 |

The LSTM is best overall and on floods, and the ANN is best on normal days. Both still miss sudden jumps: on the biggest flood, 30 April 2008, the LSTM forecast 12,922 and the river reached 17,900.

---

## 💻 Windows App

**Download:** [streamflow.exe](https://github.com/Funkevi/ANN-Streamflow-Forecasting-/releases/latest) (24 MB). Double-click it; there is nothing to install, and Python and TensorFlow are not needed.

![The Windows app comparing both models with the measured river flow](results/plots/windows_app.png)

Pick any test day with the slider, the buttons or a click on the chart. The app shows the 30 days of rain and flow the models were given, both forecasts, and what the river really did.

The exe runs the trained weights from `models/` with plain NumPy. Its self-test checks that all six scores match the notebook:

```bash
streamflow.exe --selftest                 # recompute the RMSE scores and compare them with the notebook
streamflow.exe --forecast 2008-04-30      # print one day's forecasts
```

The exe is not code-signed, so Windows SmartScreen may warn on first run. Choose **More info**, then **Run anyway**. It is a study project, not a flood-warning tool.

**Build it yourself:**

```bash
pip install numpy pyinstaller pytest
python -m pytest app                      # 5 tests
pyinstaller app/streamflow.spec --distpath dist --workpath build
```

`app/export_model.py` packs the models, scaler and river record into `app/streamflow_data.npz`. Run it again only if you retrain.
