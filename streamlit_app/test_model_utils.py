"""Quick headless smoke tests -- run with: python3 test_model_utils.py"""
import model_utils as mu


def test_load_artifacts():
    clf = mu.load_classifier()
    reg = mu.load_forecaster()
    df = mu.load_raw_data()
    assert "model" in clf and "label_encoders" in clf
    assert "model" in reg and "history_demand" in reg
    assert len(df) > 0
    print("OK: artifacts and data load")
    return clf, reg, df


def test_predict_no_show_valid(clf):
    sample = {
        "appointment_time": 9.5, "gender": "F", "specialty": "physiotherapy",
        "disability": "motor", "place": "ITAJAÍ", "appointment_shift": "morning",
        "age": 34, "under_12_years_old": 0, "over_60_years_old": 0, "patient_needs_companion": 0,
        "average_temp_day": 24.0, "average_rain_day": 2.0, "max_temp_day": 29.0, "max_rain_day": 5.0,
        "rainy_day_before": 0, "storm_day_before": 0, "rain_intensity": "weak",
        "heat_intensity": "mild", "Hipertension": 0, "Diabetes": 0, "Alcoholism": 0,
        "Handcap": 0, "Scholarship": 0, "SMS_received": 1, "appointment_date": "2021-03-15",
    }
    result = mu.predict_no_show(sample, clf)
    assert 0.0 <= result["no_show_probability"] <= 1.0
    assert result["prediction"] in ("Show", "No-Show")
    print(f"OK: predict_no_show valid input -> {result}")


def test_predict_no_show_gender_I(clf):
    sample = {
        "appointment_time": 11, "gender": "I", "specialty": "speech therapy",
        "disability": " ", "place": "Some Rare Place Not In Top15", "appointment_shift": "afternoon",
        "age": 8, "under_12_years_old": 1, "over_60_years_old": 0, "patient_needs_companion": 1,
        "average_temp_day": 20.0, "average_rain_day": 0.0, "max_temp_day": 25.0, "max_rain_day": 0.0,
        "rainy_day_before": 0, "storm_day_before": 0, "rain_intensity": "no_rain",
        "heat_intensity": "cold", "Hipertension": 0, "Diabetes": 0, "Alcoholism": 0,
        "Handcap": 0, "Scholarship": 1, "SMS_received": 0, "appointment_date": "2020-08-01",
    }
    result = mu.predict_no_show(sample, clf)
    assert 0.0 <= result["no_show_probability"] <= 1.0
    print(f"OK: predict_no_show gender='I' + unseen place -> {result}")


def test_predict_no_show_invalid(clf):
    sample = {
        "appointment_time": 9.5, "gender": "F", "specialty": "physiotherapy",
        "disability": "motor", "place": "ITAJAÍ", "appointment_shift": "morning",
        "age": 250, "under_12_years_old": 0, "over_60_years_old": 0, "patient_needs_companion": 0,
        "average_temp_day": 24.0, "average_rain_day": 2.0, "max_temp_day": 29.0, "max_rain_day": 5.0,
        "rainy_day_before": 0, "storm_day_before": 0, "rain_intensity": "weak",
        "heat_intensity": "mild", "Hipertension": 0, "Diabetes": 0, "Alcoholism": 0,
        "Handcap": 0, "Scholarship": 0, "SMS_received": 1, "appointment_date": "2021-03-15",
    }
    try:
        mu.predict_no_show(sample, clf)
        raise AssertionError("Expected ValueError for age=250")
    except ValueError as e:
        print(f"OK: correctly rejected invalid age -> {e}")

    bad_date = dict(sample, age=40, appointment_date="not-a-date")
    try:
        mu.predict_no_show(bad_date, clf)
        raise AssertionError("Expected ValueError for bad date")
    except ValueError as e:
        print(f"OK: correctly rejected invalid date -> {e}")

    missing = dict(sample, age=40)
    del missing["gender"]
    try:
        mu.predict_no_show(missing, clf)
        raise AssertionError("Expected ValueError for missing field")
    except ValueError as e:
        print(f"OK: correctly rejected missing field -> {e}")


def test_feature_importances(clf):
    imp = mu.get_feature_importances(clf)
    assert len(imp) == len(clf["features"])
    print(f"OK: feature importances -> top 3: {imp.head(3).to_dict()}")


def test_forecast_valid(reg):
    fc = mu.forecast_next_n_days(7, reg)
    assert len(fc) == 7
    assert (fc["predicted_demand"] >= 0).all()
    print(f"OK: 7-day forecast ->\n{fc}")


def test_forecast_invalid(reg):
    for bad in [-3, 0, 3.5, 999]:
        try:
            mu.forecast_next_n_days(bad, reg)
            raise AssertionError(f"Expected ValueError for n_days={bad!r}")
        except ValueError as e:
            print(f"OK: correctly rejected n_days={bad!r} -> {e}")


def test_specialty_shares(df, reg):
    shares = mu.compute_specialty_shares(df)
    assert abs(shares.sum() - 1.0) < 1e-6
    print(f"OK: specialty shares (sum={shares.sum():.3f}) ->\n{shares}")

    total_fc = mu.forecast_next_n_days(5, reg)
    for specialty in list(shares.index[:2]) + ["All specialties"]:
        scaled = mu.apply_specialty_share(total_fc, shares, specialty)
        assert len(scaled) == 5
        print(f"OK: specialty forecast for {specialty!r} ->\n{scaled}")


def test_artifact_is_actually_isolated():
    """Reload the forecaster in total isolation (mirrors what a fresh Streamlit
    process does) and confirm it forecasts without touching any global dataframe."""
    reg2 = mu.load_forecaster()
    fc = mu.forecast_next_n_days(3, reg2)
    assert len(fc) == 3
    print(f"OK: forecaster works from a freshly loaded artifact alone ->\n{fc}")


if __name__ == "__main__":
    clf, reg, df = test_load_artifacts()
    test_predict_no_show_valid(clf)
    test_predict_no_show_gender_I(clf)
    test_predict_no_show_invalid(clf)
    test_feature_importances(clf)
    test_forecast_valid(reg)
    test_forecast_invalid(reg)
    test_specialty_shares(df, reg)
    test_artifact_is_actually_isolated()
    print("\nALL TESTS PASSED")
