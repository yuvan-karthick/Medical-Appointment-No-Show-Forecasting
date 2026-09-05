"""Runs app.py through Streamlit's AppTest harness -- this actually executes the
script (unlike a plain curl to the server), so it catches real runtime exceptions,
including ones inside cached functions and widget callbacks."""
from streamlit.testing.v1 import AppTest


def check_no_exceptions(at, label):
    if at.exception:
        print(f"\n!!! EXCEPTION during {label} !!!")
        for e in at.exception:
            print(e)
        raise SystemExit(1)
    print(f"OK: {label} — no exceptions")


print("=== Initial run (app load, default tab) ===")
at = AppTest.from_file("app.py", default_timeout=60)
at.run()
check_no_exceptions(at, "initial app load")
print(f"  Tabs found: {len(at.tabs)}")
print(f"  Title: {at.title[0].value if at.title else '(none)'}")

print("\n=== Tab 1: No-show risk form -- fill and submit ===")
# Widget order within the form follows creation order in app.py
at.date_input[0].set_value("2021-03-15")
at.selectbox[0].set_value("afternoon")     # appt_shift
at.slider[0].set_value(10)                  # appt_time
at.selectbox[1].set_value("physiotherapy")  # specialty
# leave place/gender/disability at defaults
at.number_input[0].set_value(34)            # age
at.checkbox[4].set_value(True)              # SMS_received (5th checkbox in form)
form_buttons = [b for b in at.button]
form_buttons[0].click()
at.run()
check_no_exceptions(at, "risk form submission")
print(f"  Markdown blocks after submit: {len(at.markdown)}")

print("\n=== Tab 2: Demand forecast -- generate forecast ===")
at.tabs[1].active = True
at.run()
check_no_exceptions(at, "switch to forecast tab")
# The forecast button is the only plain st.button in the app (index depends on order
# of appearance -- form submit buttons render first, so re-fetch fresh each time)
forecast_buttons = [b for b in at.button if b.label == "Generate forecast"]
forecast_buttons[0].click()
at.run()
check_no_exceptions(at, "generate forecast")
dataframes = at.dataframe
print(f"  Dataframes rendered: {len(dataframes)}")

print("\n=== Tab 3: Insights ===")
at.tabs[2].active = True
at.run()
check_no_exceptions(at, "switch to insights tab")

print("\n=== Tab 4: About ===")
at.tabs[3].active = True
at.run()
check_no_exceptions(at, "switch to about tab")
print(f"  Tables rendered: {len(at.table)}")

print("\nALL APP TESTS PASSED -- no exceptions across all four tabs")
