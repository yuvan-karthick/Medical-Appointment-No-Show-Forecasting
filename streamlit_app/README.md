# Clinic Operations Dashboard

Streamlit app for no-show risk prediction and daily demand forecasting.

## Setup

```bash
pip install -r requirements.txt
```

## Run locally

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

## Files

- `app.py` — Streamlit UI (4 tabs: No-Show Risk, Demand Forecast, Insights & Patterns, About)
- `model_utils.py` — all prediction/forecasting logic, kept free of any Streamlit import
  so it can be tested independently of the UI
- `models/noshow_classifier.pkl`, `models/demand_forecaster.pkl` — trained model artifacts
  (self-contained: no dependency on the training notebook or its variables)
- `Medical_appointment_data.csv` — historical data, used for the Insights tab and for
  computing specialty demand shares
- `test_model_utils.py` — headless unit tests for the prediction/forecasting logic
  (`python3 test_model_utils.py`)
- `test_app_run.py` — runs the actual Streamlit script end-to-end via Streamlit's
  `AppTest` harness and asserts no exceptions across all four tabs, including form
  submission and forecast generation (`python3 test_app_run.py`)

## Known limitations (also shown in-app)

- No-show classifier F1 (~0.64) is below the 0.70 target — this dataset has no
  booking-lead-time or per-patient no-show history field, typically the strongest
  no-show predictors, and they aren't available here.
- Demand forecaster R² is below the 0.65 target. Multi-day forecasts are meaningfully
  less accurate than one-step forecasts because errors compound recursively — both
  numbers are shown in the app rather than only the more flattering one-step figure.
  A naive "predict yesterday's number" baseline is competitive with the trained model
  on average error over the evaluated test period.
- Specialty-level forecasts are a historical-share heuristic (total forecast × that
  specialty's recent share of appointments), not an independently trained per-specialty
  model.
- Weather is intentionally excluded from the demand forecaster (no real future-weather
  source is available at deployment time), even though it was a meaningful historical
  signal.
