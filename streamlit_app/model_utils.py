"""
Core model-loading, prediction, and forecasting logic for the clinic dashboard.

Deliberately kept free of any `streamlit` import so it can be unit-tested with plain
Python (see test_model_utils.py) -- the Streamlit app (app.py) only calls into this
module, it never re-implements this logic inline.
"""
import os
import numpy as np
import pandas as pd
import joblib
import holidays

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSIFIER_PATH = os.path.join(BASE_DIR, "models", "noshow_classifier.pkl")
FORECASTER_PATH = os.path.join(BASE_DIR, "models", "demand_forecaster.pkl")
DATA_PATH = os.path.join(BASE_DIR, "Medical_appointment_data.csv")


# --------------------------------------------------------------------------- #
# Artifact loading
# --------------------------------------------------------------------------- #
def load_classifier(path: str = CLASSIFIER_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Classifier artifact not found at {path}. Run the notebook's "
            f"'Save the classifier for reuse' cell first."
        )
    return joblib.load(path)


def load_forecaster(path: str = FORECASTER_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Forecaster artifact not found at {path}. Run the notebook's "
            f"'Save the forecasting model for reuse' cell first."
        )
    return joblib.load(path)


def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at {path}.")
    df = pd.read_csv(path)
    df["appointment_date"] = pd.to_datetime(df["appointment_date_continuous"])
    df["target"] = (df["no_show"] == "yes").astype(int)
    return df


# --------------------------------------------------------------------------- #
# No-show classification
# --------------------------------------------------------------------------- #
REQUIRED_PATIENT_FIELDS = [
    "appointment_time", "gender", "specialty", "disability", "place",
    "appointment_shift", "age", "under_12_years_old", "over_60_years_old",
    "patient_needs_companion", "average_temp_day", "average_rain_day",
    "max_temp_day", "max_rain_day", "rainy_day_before", "storm_day_before",
    "rain_intensity", "heat_intensity", "Hipertension", "Diabetes",
    "Alcoholism", "Handcap", "Scholarship", "SMS_received", "appointment_date",
]
BINARY_FIELDS = [
    "under_12_years_old", "over_60_years_old", "patient_needs_companion",
    "rainy_day_before", "storm_day_before", "Hipertension", "Diabetes",
    "Alcoholism", "Handcap", "Scholarship", "SMS_received",
]
VALID_GENDERS = ("M", "F", "I")  # 'I' appears in the source data (~0.2% of rows)


def predict_no_show(patient_input: dict, artifact: dict) -> dict:
    """
    Predict no-show probability for a single appointment.

    Raises: ValueError on missing fields or out-of-range values -- callers (the
    Streamlit form) are expected to catch this and show a friendly error, not crash.
    """
    missing = [f for f in REQUIRED_PATIENT_FIELDS if f not in patient_input]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}")

    if not (0 <= patient_input["age"] <= 120):
        raise ValueError(f"age must be between 0 and 120, got {patient_input['age']}")
    if patient_input["gender"] not in VALID_GENDERS:
        raise ValueError(f"gender must be one of {VALID_GENDERS}, got {patient_input['gender']!r}")
    for f in BINARY_FIELDS:
        if patient_input[f] not in (0, 1):
            raise ValueError(f"{f} must be 0 or 1, got {patient_input[f]!r}")
    if not (-10 <= patient_input["average_temp_day"] <= 45):
        raise ValueError(f"average_temp_day looks out of range: {patient_input['average_temp_day']}")
    if patient_input["average_rain_day"] < 0 or patient_input["max_rain_day"] < 0:
        raise ValueError("rain values cannot be negative")

    try:
        appt_date = pd.to_datetime(patient_input["appointment_date"])
    except Exception as e:
        raise ValueError(f"Invalid appointment_date: {patient_input['appointment_date']!r} ({e})")

    def safe_encode(le, value):
        value = str(value)
        if value in le.classes_:
            return le.transform([value])[0]
        for fallback in ("Other", "Unknown"):
            if fallback in le.classes_:
                return le.transform([fallback])[0]
        return le.transform([le.classes_[0]])[0]

    place_val = patient_input["place"] if patient_input["place"] in artifact["top_places"] else "Other"

    row = {
        "appointment_time": patient_input["appointment_time"],
        "gender_enc": safe_encode(artifact["label_encoders"]["gender"], patient_input["gender"]),
        "specialty_enc": safe_encode(artifact["label_encoders"]["specialty"], patient_input["specialty"]),
        "disability_enc": safe_encode(artifact["label_encoders"]["disability"], patient_input["disability"]),
        "place_grouped_enc": safe_encode(artifact["label_encoders"]["place_grouped"], place_val),
        "appointment_shift_enc": safe_encode(artifact["label_encoders"]["appointment_shift"], patient_input["appointment_shift"]),
        "age": patient_input["age"],
        "under_12_years_old": patient_input["under_12_years_old"],
        "over_60_years_old": patient_input["over_60_years_old"],
        "patient_needs_companion": patient_input["patient_needs_companion"],
        "average_temp_day": patient_input["average_temp_day"],
        "average_rain_day": patient_input["average_rain_day"],
        "max_temp_day": patient_input["max_temp_day"],
        "max_rain_day": patient_input["max_rain_day"],
        "rainy_day_before": patient_input["rainy_day_before"],
        "storm_day_before": patient_input["storm_day_before"],
        "rain_intensity_enc": safe_encode(artifact["label_encoders"]["rain_intensity"], patient_input["rain_intensity"]),
        "heat_intensity_enc": safe_encode(artifact["label_encoders"]["heat_intensity"], patient_input["heat_intensity"]),
        "Hipertension": patient_input["Hipertension"],
        "Diabetes": patient_input["Diabetes"],
        "Alcoholism": patient_input["Alcoholism"],
        "Handcap": patient_input["Handcap"],
        "Scholarship": patient_input["Scholarship"],
        "SMS_received": patient_input["SMS_received"],
        "month": appt_date.month,
        "day_of_week": appt_date.dayofweek,
        "week_of_year": int(appt_date.isocalendar().week),
        "is_weekend": int(appt_date.dayofweek >= 5),
    }
    X_row = pd.DataFrame([row])[artifact["features"]]
    prob = artifact["model"].predict_proba(X_row)[0, 1]
    label = "No-Show" if prob >= artifact["threshold"] else "Show"
    return {
        "no_show_probability": float(prob),
        "prediction": label,
        "threshold": float(artifact["threshold"]),
    }


def get_feature_importances(artifact: dict) -> pd.Series:
    """Works for tree models (feature_importances_) and the LR pipeline (coef_)."""
    model = artifact["model"]
    feature_names = artifact["features"]
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "named_steps"):
        vals = np.abs(model.named_steps["clf"].coef_[0])
    else:
        vals = np.abs(model.coef_[0])
    return pd.Series(vals, index=feature_names).sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Demand forecasting
# --------------------------------------------------------------------------- #
def recursive_forecast(model, history_demand, start_date, n_days, feature_list,
                        start_days_since_start, used_log_target=False, br_state="SC"):
    """
    Recursively forecasts n_days forward, feeding each prediction back in as the next
    day's lag/rolling/EMA history. This is the single source of truth for the recursive
    forecasting logic -- both real forecasting (forecast_next_n_days) and any offline
    walk-forward evaluation should call this same function so they can't diverge.
    """
    history = list(history_demand[-30:])
    future_holidays = holidays.Brazil(state=br_state, years=range(start_date.year, start_date.year + 2))
    preds = []
    for step in range(n_days):
        d = start_date + pd.Timedelta(days=step)
        row = {
            "day_of_week": d.dayofweek, "month": d.month,
            "week_of_year": int(d.isocalendar().week), "quarter": d.quarter,
            "day_of_month": d.day, "day_of_year": d.dayofyear,
            "is_weekend": int(d.dayofweek >= 5),
            "is_month_start": int(d.is_month_start), "is_month_end": int(d.is_month_end),
            "is_holiday": int(d.date() in future_holidays),
            "weekday_sin": np.sin(2 * np.pi * d.dayofweek / 7), "weekday_cos": np.cos(2 * np.pi * d.dayofweek / 7),
            "month_sin": np.sin(2 * np.pi * d.month / 12), "month_cos": np.cos(2 * np.pi * d.month / 12),
            "days_since_start": start_days_since_start + step,
            "lag_1": history[-1], "lag_7": history[-7], "lag_14": history[-14],
            "rolling_7": np.mean(history[-7:]), "rolling_14": np.mean(history[-14:]),
            "rolling_std_7": np.std(history[-7:]),
            "ema_7": pd.Series(history[-7:]).ewm(span=7, adjust=False).mean().iloc[-1],
            "ema_14": pd.Series(history[-14:]).ewm(span=14, adjust=False).mean().iloc[-1],
        }
        X_row = pd.DataFrame([row])[feature_list]
        raw_pred = model.predict(X_row)[0]
        pred = max(0, np.expm1(raw_pred) if used_log_target else raw_pred)
        preds.append(pred)
        history.append(pred)
    return np.array(preds)


def forecast_next_n_days(n_days: int, artifact: dict) -> pd.DataFrame:
    """
    Roll the saved forecasting model forward n_days. Fully self-contained: uses only
    what's stored in `artifact` -- no dependency on any external dataframe.
    Raises: ValueError if n_days is not a positive integer, or too large to be reliable.
    """
    if not isinstance(n_days, (int, np.integer)) or n_days <= 0:
        raise ValueError(f"n_days must be a positive integer, got {n_days!r}")
    if n_days > 30:
        raise ValueError(
            "Forecasting more than 30 days ahead from lag features compounds error "
            "quickly and is not recommended -- keep n_days <= 30."
        )

    start_date = artifact["last_date"] + pd.Timedelta(days=1)
    preds = recursive_forecast(
        model=artifact["model"],
        history_demand=artifact["history_demand"],
        start_date=start_date,
        n_days=n_days,
        feature_list=artifact["features"],
        start_days_since_start=artifact["last_days_since_start"] + 1,
        used_log_target=artifact.get("used_log_target", False),
        br_state=artifact.get("br_holidays_state", "SC"),
    )
    dates = [start_date + pd.Timedelta(days=i) for i in range(n_days)]
    return pd.DataFrame({"date": dates, "predicted_demand": np.round(preds, 1)})


# --------------------------------------------------------------------------- #
# Specialty-level breakdown
#
# The trained forecaster predicts TOTAL daily demand only -- there is no separately
# trained per-specialty model (that's flagged as future work in the notebook). To still
# offer a specialty filter in the UI, each specialty's forecast is the total forecast
# multiplied by that specialty's historical share of daily demand. This is a transparent
# heuristic, not a modeled forecast, and the UI must say so.
# --------------------------------------------------------------------------- #
def compute_specialty_shares(df: pd.DataFrame, trailing_days: int = 90) -> pd.Series:
    """Each specialty's share of total appointment volume over the most recent
    `trailing_days` of data. Returns a Series summing to 1.0, indexed by specialty."""
    cutoff = df["appointment_date"].max() - pd.Timedelta(days=trailing_days)
    recent = df[df["appointment_date"] >= cutoff]
    counts = recent["specialty"].value_counts()
    shares = counts / counts.sum()
    return shares.sort_values(ascending=False)


def apply_specialty_share(total_forecast: pd.DataFrame, shares: pd.Series, specialty: str) -> pd.DataFrame:
    """Scales a total-demand forecast DataFrame down to one specialty using its
    historical share. `specialty` may be 'All specialties' to return the total unscaled."""
    out = total_forecast.copy()
    if specialty == "All specialties":
        out["predicted_demand"] = out["predicted_demand"].round(1)
        return out
    share = shares.get(specialty, 0.0)
    out["predicted_demand"] = (out["predicted_demand"] * share).round(1)
    return out
