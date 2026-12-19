import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PowerPulse", page_icon="⚡")
st.title("PowerPulse")
st.caption("Building energy and peak-overload estimates")

@st.cache_resource
def load_models():
    return joblib.load("energy_model.joblib"), joblib.load("overload_model.joblib")

st.write("Enter one building-day. The saved pipelines must include all preprocessing steps.")
with st.form("building_input"):
    building_type = st.selectbox("Building type", ["Office", "Residential", "Hotel", "Mall", "Warehouse", "Hospital"])
    floor_area_m2 = st.number_input("Floor area (m²)", min_value=100.0, value=5000.0, step=100.0)
    year_built = st.number_input("Year built", min_value=1900, max_value=2026, value=2000)
    floors = st.number_input("Number of floors", min_value=1, max_value=100, value=5)
    occupancy_pct = st.slider("Occupancy (%)", 0, 100, 70)
    month = st.selectbox("Month", list(range(1, 13)), index=5)
    city = st.selectbox("City", ["Delhi", "Mumbai", "Ahmedabad", "Bengaluru", "Chennai", "Kolkata"])
    avg_temp_c = st.number_input("Average temperature (°C)", min_value=-10.0, max_value=60.0, value=27.0)
    humidity_pct = st.slider("Humidity (%)", 0, 100, 60)
    day_type = st.selectbox("Day type", ["Weekday", "Saturday", "Sunday"])
    solar_panels = st.selectbox("Solar panels", [0, 1])
    hvac_type = st.selectbox("HVAC type", ["Central", "Split", "VRF", "No HVAC"])
    insulation = st.selectbox("Insulation", ["Poor", "Average", "Good"])
    led_lighting_pct = st.slider("LED lighting (%)", 0, 100, 50)
    ev_chargers = st.number_input("EV chargers", min_value=0, max_value=20, value=0)
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        energy_model, overload_model = load_models()
        row = pd.DataFrame([{
            "building_type": building_type,
            "floor_area_m2": floor_area_m2,
            "year_built": year_built,
            "floors": floors,
            "occupancy_pct": occupancy_pct,
            "month": month,
            "city": city,
            "avg_temp_c": avg_temp_c,
            "humidity_pct": humidity_pct,
            "day_type": day_type,
            "solar_panels": solar_panels,
            "hvac_type": hvac_type,
            "insulation": insulation,
            "led_lighting_pct": led_lighting_pct,
            "ev_chargers": ev_chargers,
        }])
        energy = float(energy_model.predict(row)[0])
        overload = float(overload_model.predict_proba(row)[0, 1])
        st.metric("Predicted daily energy", f"{energy:.2f} MWh")
        st.metric("Peak-overload probability", f"{overload:.1%}")
        st.caption("Prototype estimate; validate before operational use.")
    except FileNotFoundError:
        st.error("Model files are missing. Export the trained pipelines as energy_model.joblib and overload_model.joblib, then place them beside app.py.")
