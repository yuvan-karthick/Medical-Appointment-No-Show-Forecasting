"""
Clinic Operations Dashboard
- No-show risk prediction for individual appointments
- Daily demand forecasting (overall + specialty breakdown)
- Data-driven insights and intervention recommendations

Run locally with:  streamlit run app.py
"""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import model_utils as mu

st.set_page_config(page_title="Clinic Operations Dashboard", page_icon="🏥", layout="wide")


# --------------------------------------------------------------------------- #
# Cached loaders -- run once per server process, not once per interaction
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models...")
def get_artifacts():
    clf = mu.load_classifier()
    reg = mu.load_forecaster()
    return clf, reg


@st.cache_data(show_spinner="Loading appointment data...")
def get_data():
    return mu.load_raw_data()


@st.cache_data(show_spinner=False)
def get_specialty_shares(_df):
    return mu.compute_specialty_shares(_df)


@st.cache_data(show_spinner=False)
def get_seasonal_weather_defaults(_df):
    """Typical weather by month, used to pre-fill the risk-prediction form so staff
    don't have to look up historical weather themselves."""
    monthly = (_df.groupby(_df["appointment_date"].dt.month)
                  .agg(average_temp_day=("average_temp_day", "mean"),
                       average_rain_day=("average_rain_day", "mean"),
                       max_temp_day=("max_temp_day", "mean"),
                       max_rain_day=("max_rain_day", "mean"))
                  .round(1))
    return monthly


try:
    clf_artifact, reg_artifact = get_artifacts()
    df = get_data()
    specialty_shares = get_specialty_shares(df)
    monthly_weather = get_seasonal_weather_defaults(df)
    LOAD_ERROR = None
except Exception as e:
    LOAD_ERROR = str(e)

st.title("🏥 Clinic Operations Dashboard")
st.caption("No-show risk prediction · Demand forecasting · Operational insights")

if LOAD_ERROR:
    st.error(
        f"Couldn't load the models or data needed for this dashboard: {LOAD_ERROR}\n\n"
        "Make sure `models/noshow_classifier.pkl`, `models/demand_forecaster.pkl`, and "
        "`Medical_appointment_data.csv` are present next to this app."
    )
    st.stop()

TAB_RISK, TAB_FORECAST, TAB_INSIGHTS, TAB_ABOUT = st.tabs(
    ["🩺 No-Show Risk", "📈 Demand Forecast", "📊 Insights & Patterns", "ℹ️ About This Tool"]
)

SPECIALTIES = sorted(df["specialty"].dropna().unique().tolist())
DISABILITIES = sorted(df["disability"].dropna().unique().tolist())
RAIN_LEVELS = ["no_rain", "weak", "moderate", "heavy"]
HEAT_LEVELS = ["cold", "mild", "warm", "heavy_warm", "heavy_cold"]
TOP_PLACES = clf_artifact["top_places"]
GENDER_LABELS = {"F": "Female", "M": "Male", "I": "Other / unspecified"}


# =========================================================================== #
# TAB 1 -- No-show risk prediction
# =========================================================================== #
with TAB_RISK:
    st.subheader("Predict no-show risk for an appointment")
    st.caption(
        "Fill in the appointment details below. Weather fields are pre-filled with "
        "typical values for the selected month — override them if you have a specific forecast."
    )

    with st.form("risk_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Appointment**")
            appt_date = st.date_input("Appointment date", value=dt.date(2021, 3, 15))
            appt_shift = st.selectbox("Shift", ["morning", "afternoon"])
            appt_time = st.slider("Appointment hour", min_value=7, max_value=18, value=10)
            specialty = st.selectbox("Specialty", SPECIALTIES)
            place = st.selectbox(
                "Patient's city",
                TOP_PLACES + ["Other (not in top cities)"],
                help="Cities outside the model's top known cities are grouped as 'Other'.",
            )

        with col2:
            st.markdown("**Patient**")
            gender = st.selectbox("Gender", list(GENDER_LABELS.keys()), format_func=lambda g: GENDER_LABELS[g])
            age = st.number_input("Age", min_value=0, max_value=120, value=34)
            disability = st.selectbox("Disability", DISABILITIES, format_func=lambda d: "None" if d.strip() == "" else d.title())
            needs_companion = st.checkbox("Needs a companion")
            scholarship = st.checkbox("On a welfare/scholarship program")
            sms_received = st.checkbox("SMS reminder sent", value=True)

        with col3:
            st.markdown("**Health conditions**")
            hipertension = st.checkbox("Hypertension")
            diabetes = st.checkbox("Diabetes")
            alcoholism = st.checkbox("Alcoholism")
            handicap = st.checkbox("Registered disability/handicap flag")

        st.markdown("**Weather on appointment day** *(pre-filled from seasonal averages — adjust if known)*")
        default_month = appt_date.month
        defaults = (monthly_weather.loc[default_month] if default_month in monthly_weather.index
                    else monthly_weather.mean())
        wcol1, wcol2, wcol3, wcol4 = st.columns(4)
        with wcol1:
            avg_temp = st.number_input("Avg. temperature (°C)", value=float(defaults["average_temp_day"]))
        with wcol2:
            avg_rain = st.number_input("Avg. rainfall (mm)", value=float(defaults["average_rain_day"]), min_value=0.0)
        with wcol3:
            max_temp = st.number_input("Max. temperature (°C)", value=float(defaults["max_temp_day"]))
        with wcol4:
            max_rain = st.number_input("Max. rainfall (mm)", value=float(defaults["max_rain_day"]), min_value=0.0)

        wcol5, wcol6, wcol7, wcol8 = st.columns(4)
        with wcol5:
            rain_intensity = st.selectbox("Rain intensity", RAIN_LEVELS)
        with wcol6:
            heat_intensity = st.selectbox("Heat intensity", HEAT_LEVELS)
        with wcol7:
            rainy_before = st.checkbox("Rainy the day before")
        with wcol8:
            storm_before = st.checkbox("Storm the day before")

        submitted = st.form_submit_button("Predict no-show risk", type="primary", width='stretch')

    if submitted:
        patient_input = {
            "appointment_time": float(appt_time),
            "gender": gender,
            "specialty": specialty,
            "disability": disability,
            "place": place if place != "Other (not in top cities)" else "Other",
            "appointment_shift": appt_shift,
            "age": int(age),
            "under_12_years_old": int(age < 12),
            "over_60_years_old": int(age >= 60),
            "patient_needs_companion": int(needs_companion),
            "average_temp_day": float(avg_temp),
            "average_rain_day": float(avg_rain),
            "max_temp_day": float(max_temp),
            "max_rain_day": float(max_rain),
            "rainy_day_before": int(rainy_before),
            "storm_day_before": int(storm_before),
            "rain_intensity": rain_intensity,
            "heat_intensity": heat_intensity,
            "Hipertension": int(hipertension),
            "Diabetes": int(diabetes),
            "Alcoholism": int(alcoholism),
            "Handcap": int(handicap),
            "Scholarship": int(scholarship),
            "SMS_received": int(sms_received),
            "appointment_date": appt_date.isoformat(),
        }
        try:
            with st.spinner("Scoring appointment..."):
                result = mu.predict_no_show(patient_input, clf_artifact)
        except ValueError as e:
            st.error(f"Couldn't score this appointment: {e}")
        else:
            prob = result["no_show_probability"]
            label = result["prediction"]
            rcol1, rcol2 = st.columns([1, 2])
            with rcol1:
                color = "#d62728" if label == "No-Show" else "#2ca02c"
                st.markdown(
                    f"<div style='padding:1.2rem;border-radius:0.6rem;background:{color}22;"
                    f"border:1px solid {color};text-align:center;'>"
                    f"<div style='font-size:0.9rem;color:#555;'>Prediction</div>"
                    f"<div style='font-size:2rem;font-weight:700;color:{color};'>{label}</div>"
                    f"<div style='font-size:0.85rem;color:#555;margin-top:0.4rem;'>"
                    f"No-show probability: <b>{prob:.1%}</b><br>Decision threshold: {result['threshold']:.1%}"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            with rcol2:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": color},
                        "steps": [
                            {"range": [0, result["threshold"] * 100], "color": "#eafaf1"},
                            {"range": [result["threshold"] * 100, 100], "color": "#fdecea"},
                        ],
                        "threshold": {"line": {"color": "black", "width": 3},
                                      "thickness": 0.9, "value": result["threshold"] * 100},
                    },
                    title={"text": "No-show risk"},
                ))
                fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
                st.plotly_chart(fig, width='stretch')

            if label == "No-Show":
                st.info(
                    "💡 **Suggested action:** consider a confirmation call, a reminder closer to "
                    "the appointment time, or offering to reschedule to a lower-risk slot "
                    "(see the Insights tab for which slots run lowest risk)."
                )


# =========================================================================== #
# TAB 2 -- Demand forecasting
# =========================================================================== #
with TAB_FORECAST:
    st.subheader("Forecast upcoming appointment demand")
    st.caption(
        f"Forecast is trained on data through **{reg_artifact['last_date'].date()}** — "
        "'forecast from here' always means the days immediately following that date."
    )

    fcol1, fcol2 = st.columns([1, 1])
    with fcol1:
        horizon = st.slider("Forecast horizon (days)", min_value=1, max_value=30, value=7)
    with fcol2:
        specialty_choice = st.selectbox(
            "Specialty filter", ["All specialties"] + list(specialty_shares.index),
            help="Specialty forecasts are the total forecast scaled by that specialty's "
                 "recent historical share of appointments — see note below.",
        )

    if st.button("Generate forecast", type="primary"):
        try:
            with st.spinner(f"Forecasting {horizon} day(s) ahead..."):
                total_forecast = mu.forecast_next_n_days(int(horizon), reg_artifact)
                shown_forecast = mu.apply_specialty_share(total_forecast, specialty_shares, specialty_choice)
        except ValueError as e:
            st.error(f"Couldn't generate a forecast: {e}")
        else:
            # Recent actual history for context, on the same total/specialty basis
            history_window = df[df["appointment_date"] > reg_artifact["last_date"] - pd.Timedelta(days=30)]
            if specialty_choice != "All specialties":
                history_window = history_window[history_window["specialty"] == specialty_choice]
            recent_actual = (history_window.groupby("appointment_date").size()
                              .reindex(pd.date_range(reg_artifact["last_date"] - pd.Timedelta(days=29),
                                                      reg_artifact["last_date"]), fill_value=0))

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=recent_actual.index, y=recent_actual.values,
                                      mode="lines", name="Recent actual demand", line=dict(color="#1f77b4")))
            fig.add_trace(go.Scatter(x=shown_forecast["date"], y=shown_forecast["predicted_demand"],
                                      mode="lines+markers", name="Forecast",
                                      line=dict(color="#ff7f0e", dash="dash")))
            fig.update_layout(
                title=f"Demand forecast — {specialty_choice}",
                xaxis_title="Date", yaxis_title="Appointments",
                height=420, legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, width='stretch')

            st.dataframe(shown_forecast.rename(
                columns={"date": "Date", "predicted_demand": "Predicted appointments"}
            ), width='stretch', hide_index=True)

            total_expected = shown_forecast["predicted_demand"].sum()
            st.metric(f"Total expected appointments over {horizon} day(s)", f"{total_expected:,.0f}")

    with st.expander("⚠️ Important limitations of this forecast — read before relying on it for staffing"):
        st.markdown(f"""
- **This model forecasts total daily demand only.** There is no separately trained
  per-specialty model — specialty forecasts above are the total forecast scaled by that
  specialty's share of appointments over the last 90 days of data. This is a transparent
  heuristic, not an independently modeled forecast.
- **Multi-day forecasts compound error.** Each day's forecast is generated using the
  *model's own previous predictions* as history, not real data (a real deployment can't know
  the future). On this dataset's held-out test period, the honest recursive 7-day accuracy is
  **R² ≈ {reg_artifact['metrics'].get('recursive_7day_r2', float('nan')):.2f}**, noticeably
  lower than the one-step R² ≈ {reg_artifact['metrics'].get('r2', float('nan')):.2f} you may
  see quoted elsewhere.
- **A naive "predict yesterday's number" baseline is competitive with this model** on
  average error (MAE/sMAPE) over the evaluated test period, even though this model explains
  more variance (R²). Use the forecast as one directional input, not a precise headcount.
- **Weather is intentionally excluded** from this forecaster (a real future weather forecast
  isn't available at deployment time in this project), even though weather was a meaningful
  signal historically. This is a known, deliberate trade-off, not an oversight.
""")


# =========================================================================== #
# TAB 3 -- Insights & patterns
# =========================================================================== #
with TAB_INSIGHTS:
    st.subheader("What actually drives no-shows and demand in this data")

    df["no_show_flag"] = (df["no_show"] == "yes").astype(int)
    df["weekday"] = df["appointment_date"].dt.day_name()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    icol1, icol2 = st.columns(2)

    with icol1:
        st.markdown("##### Top model features driving no-show predictions")
        importances = mu.get_feature_importances(clf_artifact).head(10).sort_values()
        fig = px.bar(importances, orientation="h", labels={"value": "Importance", "index": ""})
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, width='stretch')

    with icol2:
        st.markdown("##### No-show rate by specialty")
        by_spec = df.groupby("specialty")["no_show_flag"].mean().sort_values(ascending=False)
        fig = px.bar(by_spec, labels={"value": "No-show rate", "specialty": ""})
        fig.update_layout(showlegend=False, height=380, yaxis_tickformat=".0%")
        st.plotly_chart(fig, width='stretch')

    icol3, icol4 = st.columns(2)
    with icol3:
        st.markdown("##### No-show rate by age group")
        df["age_bucket"] = pd.cut(df["age"], bins=[0, 12, 18, 30, 45, 60, 120],
                                   labels=["0-12", "13-18", "19-30", "31-45", "46-60", "60+"])
        by_age = df.groupby("age_bucket", observed=True)["no_show_flag"].mean()
        fig = px.bar(by_age, labels={"value": "No-show rate", "age_bucket": ""})
        fig.update_layout(showlegend=False, height=340, yaxis_tickformat=".0%")
        st.plotly_chart(fig, width='stretch')

    with icol4:
        st.markdown("##### No-show rate by appointment shift")
        by_shift = df.groupby("appointment_shift")["no_show_flag"].mean()
        fig = px.bar(by_shift, labels={"value": "No-show rate", "appointment_shift": ""})
        fig.update_layout(showlegend=False, height=340, yaxis_tickformat=".0%")
        st.plotly_chart(fig, width='stretch')

    st.markdown("---")
    st.markdown("##### Demand patterns")
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        by_weekday = df.groupby("weekday").size().reindex(weekday_order)
        fig = px.bar(by_weekday, labels={"value": "Appointments", "weekday": ""}, title="Volume by weekday")
        fig.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig, width='stretch')
    with dcol2:
        by_place = df["place"].value_counts().head(10)
        fig = px.bar(by_place, labels={"value": "Appointments", "place": ""}, title="Volume by top 10 cities")
        fig.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig, width='stretch')

    monthly_volume = df.groupby(df["appointment_date"].dt.to_period("M")).size()
    monthly_volume.index = monthly_volume.index.astype(str)
    fig = px.line(monthly_volume, labels={"value": "Appointments", "appointment_date": "Month"},
                  title="Monthly volume over time — note the sharp swings")
    fig.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig, width='stretch')
    st.caption(
        "Monthly volume swings by more than 10x across the dataset (e.g. ~650 in one month vs. "
        "~19,500 in another) — this volatility is why the demand forecast should be treated as "
        "directional, not precise. See the Demand Forecast tab's limitations note."
    )

    st.markdown("---")
    st.markdown("##### Recommendations for intervention strategies")
    st.markdown("""
1. **Target by specialty, not uniformly.** No-show rates range from ~16% (pedagogo) to ~34%
   (physiotherapy) — a ~2x spread. Concentrate confirmation calls and overbooking buffers on
   the highest-risk specialties (physiotherapy, psychotherapy) rather than applying the same
   policy clinic-wide.
2. **Young adults (19–30) are the highest-risk age group by a wide margin** (~48% no-show vs.
   ~22–35% for every other age band). This is the single strongest demographic signal in the
   data and a natural segment for a targeted reminder or scheduling-flexibility program.
3. **SMS reminders show no measurable effect in this data** (31.75% no-show with SMS vs.
   31.85% without — a statistically negligible difference). Either the current SMS program
   isn't working, is already being sent to a self-selected mix of patients that cancels out
   the effect, or the message content/timing needs to change. Worth testing a redesigned
   reminder (e.g. requiring a confirmation reply) rather than assuming reminders help as-is.
4. **Morning appointments have a modestly higher no-show rate than afternoon** (33.0% vs.
   30.7%). If capacity allows, bias higher-value or harder-to-reschedule appointment types
   toward afternoon slots.
5. **Scholarship/welfare status and weekday show negligible effect** on no-show — not useful
   targeting variables on their own, despite being intuitive candidates.
6. **For staffing, use the demand forecast as a directional signal, not a precise headcount** —
   see the explicit accuracy caveats in the Demand Forecast tab before committing to
   fixed daily staffing based on it.
""")


# =========================================================================== #
# TAB 4 -- About / model documentation
# =========================================================================== #
with TAB_ABOUT:
    st.subheader("About this tool")
    st.markdown("""
This dashboard is built on two models trained on the clinic's historical appointment data:

**No-show classifier** — predicts the probability that a given appointment will be a no-show.
Three algorithms were compared (Logistic Regression, LightGBM, XGBoost); LightGBM with a
class-weighted loss and an F1-optimized decision threshold was selected.

**Demand forecaster** — predicts total daily appointment volume. Three algorithms were
compared (Ridge, Random Forest, LightGBM), tuned with time-series-safe cross-validation
(`TimeSeriesSplit`, never a shuffled split), with a log-target variant evaluated as well.
""")

    mcol1, mcol2 = st.columns(2)
    with mcol1:
        st.markdown("**Classifier metrics (held-out test set)**")
        cm = clf_artifact["metrics"]
        st.table(pd.DataFrame({
            "Metric": ["Model", "F1-score", "ROC-AUC", "Precision", "Recall", "Accuracy"],
            "Value": [clf_artifact["model_name"], f"{cm['f1']:.3f}", f"{cm['roc_auc']:.3f}",
                      f"{cm['precision']:.3f}", f"{cm['recall']:.3f}", f"{cm['accuracy']:.3f}"],
        }))
    with mcol2:
        st.markdown("**Forecaster metrics (held-out test set)**")
        rm = reg_artifact["metrics"]
        st.table(pd.DataFrame({
            "Metric": ["One-step R²", "One-step MAE", "One-step sMAPE",
                       "Recursive 7-day R²", "Recursive 7-day MAE", "Recursive 7-day sMAPE"],
            "Value": [f"{rm.get('r2', float('nan')):.3f}", f"{rm.get('mae', float('nan')):.1f}",
                      f"{rm.get('smape', float('nan')):.1f}%",
                      f"{rm.get('recursive_7day_r2', float('nan')):.3f}",
                      f"{rm.get('recursive_7day_mae', float('nan')):.1f}",
                      f"{rm.get('recursive_7day_smape', float('nan')):.1f}%"],
        }))

    st.markdown("""
**Known limitations (documented, not hidden):**
- No-show F1 (~0.64) is below the project's 0.70 target — this dataset has no booking
  lead-time or per-patient no-show history field, which are typically the strongest
  predictors, and aren't available here.
- Demand R² is below the project's 0.65 target, and multi-day forecasts are less accurate
  than one-step forecasts (see Demand Forecast tab). The daily series has genuine structural
  regime shifts (e.g. a near-total collapse in Apr–May 2021) that no calendar/lag feature can
  fully anticipate without an external signal (e.g. a capacity-closure indicator), which
  isn't present in this data.
- Specialty-level forecasts are a historical-share heuristic, not an independently trained
  model per specialty.

This tool is intended to support staff judgment, not replace it.
""")
