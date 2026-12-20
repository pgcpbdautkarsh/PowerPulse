"""
PowerPulse — Building Energy & Peak-Overload Risk Predictor + Savings Advisor
Run with:
    pip install streamlit
    streamlit run app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure repo root is on sys.path so joblib can unpickle src.features.preprocessing.*
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="PowerPulse — Energy & Overload Predictor",
    page_icon="⚡",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Model artifact registry
# ---------------------------------------------------------------------------
REG_ARTIFACTS = {
    "ANN (MLP 128-64-32) — Val R² 0.9854": ROOT / "artifacts/regression/final_ann_regression.joblib",
    "XGBoost Early Stop — Val R² 0.9274": ROOT / "artifacts/regression/xgboost_earlystopping.joblib",
    "Best Regression (Poly) — Val R² 0.9568": ROOT / "artifacts/regression/best_regression.joblib",
    "Random Forest — Val R² 0.9026": ROOT / "artifacts/regression/randomforest.joblib",
    "Gradient Boosting — Val R² 0.8480": ROOT / "artifacts/regression/gradientboosting_boosting.joblib",
}

CLF_ARTIFACTS = {
    "Gradient Boosting — ROC-AUC 0.7532": ROOT / "artifacts/classification/gradientboosting_boosting.joblib",
    "Logistic Regression — ROC-AUC 0.7518": ROOT / "artifacts/classification/logistic_regression.joblib",
    "XGBoost Early Stop — ROC-AUC 0.7510": ROOT / "artifacts/classification/xgboost_earlystopping.joblib",
    "Random Forest — ROC-AUC 0.7401": ROOT / "artifacts/classification/randomforest.joblib",
    "ANN (MLP) — ROC-AUC 0.7256": ROOT / "artifacts/classification/ann_classification.joblib",
}

BUILDING_TYPES = ["Mall", "Office", "Hospital", "Hotel", "Residential", "Warehouse"]
CITIES = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Ahmedabad"]
DAY_TYPES = ["Weekday", "Saturday", "Sunday"]
HVAC_TYPES = ["Central", "Split", "VRF", "No HVAC"]
INSULATIONS = ["Poor", "Average", "Good"]

# Exact Hackathon Demo Story defaults
DEMO_PRESET = {
    "building_type": "Mall",
    "floor_area_m2": 10000,
    "year_built": 2005,
    "floors": 5,
    "occupancy_pct": 85,
    "month": 5,
    "city": "Delhi",
    "avg_temp_c": 41.0,
    "humidity_pct": 45,
    "day_type": "Weekday",
    "solar_panels": 0,
    "hvac_type": "Central",
    "insulation": "Poor",
    "led_lighting_pct": 40,
    "ev_chargers": 2,
}


@st.cache_resource
def load_artifact(path_str: str):
    return joblib.load(path_str)


def available_models(registry: dict):
    return {name: path for name, path in registry.items() if path.exists()}


def predict_both(reg_model, clf_model, df: pd.DataFrame):
    energy = float(np.clip(reg_model.predict(df)[0], 0.0, None))
    if hasattr(clf_model, "predict_proba"):
        overload_prob = float(np.clip(clf_model.predict_proba(df)[0, 1], 0.0, 1.0))
    else:
        overload_prob = float(np.clip(clf_model.predict(df)[0], 0.0, 1.0))
    return energy, overload_prob


# ---------------------------------------------------------------------------
# Sidebar — Model selection & alert configuration
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuration")

avail_reg = available_models(REG_ARTIFACTS)
avail_clf = available_models(CLF_ARTIFACTS)

if not avail_reg or not avail_clf:
    st.error(
        "Saved model artifacts not found under `artifacts/regression/` or "
        "`artifacts/classification/`. Run the training scripts first."
    )
    st.stop()

reg_choice = st.sidebar.selectbox("Regression model (`energy_mwh`)", list(avail_reg.keys()), index=0)
clf_choice = st.sidebar.selectbox("Classification model (`peak_overload`)", list(avail_clf.keys()), index=0)

threshold = st.sidebar.slider(
    "Evening-before alert threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.30,
    step=0.05,
    help="Flags peak overload risk when predicted probability ≥ threshold. "
         "0.40–0.45 balances high recall with manageable false alarms.",
)

tariff_inr_per_kwh = st.sidebar.number_input(
    "Commercial tariff (₹ / kWh) for savings",
    min_value=1.0,
    max_value=30.0,
    value=9.0,
    step=0.5,
)

# Load chosen models
try:
    reg_model = load_artifact(str(avail_reg[reg_choice]))
    clf_model = load_artifact(str(avail_clf[clf_choice]))
except Exception as exc:
    st.error(f"Could not load selected model artifact: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Header & Demo Story Button
# ---------------------------------------------------------------------------
st.title("⚡ PowerPulse — Building Energy & Peak-Overload Risk")
st.caption(
    "Team 3 · Saarthi360 ML Case Study Hackathon · Forecasts daily electricity demand "
    "(`energy_mwh`), warns of contracted-demand overload risk (`peak_overload`), "
    "and estimates retrofit savings."
)

if "inputs" not in st.session_state:
    st.session_state.inputs = DEMO_PRESET.copy()

if st.button("🎬 Load Demo Story: Delhi Mall · May · 41 °C · Poor Insulation"):
    st.session_state.inputs = DEMO_PRESET.copy()
    st.rerun()

tab_predict, tab_card = st.tabs(["🔮 Predict & Savings Advisor", "📄 Model Card"])

# ---------------------------------------------------------------------------
# Tab 1: Prediction + Savings Advisor
# ---------------------------------------------------------------------------
with tab_predict:
    d = st.session_state.inputs

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Building Profile")
        building_type = st.selectbox("Building type", BUILDING_TYPES, index=BUILDING_TYPES.index(d["building_type"]))
        city = st.selectbox("City", CITIES, index=CITIES.index(d["city"]))
        floor_area_m2 = st.number_input("Floor area (m²)", min_value=200, max_value=100000, value=int(d["floor_area_m2"]), step=250)
        floors = st.number_input("Floors", min_value=1, max_value=60, value=int(d["floors"]), step=1)
        year_built = st.slider("Year built", min_value=1970, max_value=2025, value=int(d["year_built"]))

    with col2:
        st.subheader("Weather & Calendar")
        month = st.slider("Month", min_value=1, max_value=12, value=int(d["month"]))
        day_type = st.selectbox("Day type", DAY_TYPES, index=DAY_TYPES.index(d["day_type"]))
        avg_temp_c = st.slider("Average temperature (°C)", min_value=5.0, max_value=48.0, value=float(d["avg_temp_c"]), step=0.5)
        humidity_pct = st.slider("Humidity (%)", min_value=10, max_value=100, value=int(d["humidity_pct"]))
        occupancy_pct = st.slider("Occupancy (%)", min_value=0, max_value=100, value=int(d["occupancy_pct"]))

    with col3:
        st.subheader("Equipment & Efficiency")
        hvac_type = st.selectbox("HVAC type", HVAC_TYPES, index=HVAC_TYPES.index(d["hvac_type"]))
        insulation = st.selectbox("Insulation quality", INSULATIONS, index=INSULATIONS.index(d["insulation"]))
        led_lighting_pct = st.slider("LED lighting (%)", min_value=0, max_value=100, value=int(d["led_lighting_pct"]))
        solar_panels = st.selectbox("Solar panels installed?", [0, 1], index=int(d["solar_panels"]), format_func=lambda v: "Yes" if v == 1 else "No")
        ev_chargers = st.number_input("EV chargers", min_value=0, max_value=20, value=int(d["ev_chargers"]), step=1)

    input_df = pd.DataFrame([{
        "building_type": building_type,
        "floor_area_m2": float(floor_area_m2),
        "year_built": int(year_built),
        "floors": int(floors),
        "occupancy_pct": float(occupancy_pct),
        "month": int(month),
        "city": city,
        "avg_temp_c": float(avg_temp_c),
        "humidity_pct": float(humidity_pct),
        "day_type": day_type,
        "solar_panels": int(solar_panels),
        "hvac_type": hvac_type,
        "insulation": insulation,
        "led_lighting_pct": float(led_lighting_pct),
        "ev_chargers": int(ev_chargers),
    }])

    # Persist current choices
    st.session_state.inputs = input_df.iloc[0].to_dict()

    pred_energy, pred_prob = predict_both(reg_model, clf_model, input_df)
    is_overload = pred_prob >= threshold
    intensity_kwh_m2 = (pred_energy * 1000.0) / max(floor_area_m2, 1)

    st.divider()
    st.subheader("Prediction Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Daily Energy", f"{pred_energy:.2f} MWh")
    m2.metric("Energy Intensity", f"{intensity_kwh_m2:.2f} kWh / m²")
    m3.metric("Peak Overload Probability", f"{pred_prob * 100:.1f}%")
    m4.metric(
        "Evening-Before Alert",
        "HIGH RISK" if is_overload else "NORMAL",
        delta=f"Threshold {threshold:.2f}",
        delta_color="inverse" if is_overload else "normal",
    )

    if is_overload:
        st.error(
            f"⚠️ **Overload Warning:** Probability **{pred_prob*100:.1f}%** ≥ threshold "
            f"**{threshold*100:.0f}%**. Consider pre-cooling off-peak, staggering HVAC/EV loads, "
            f"or reviewing the Savings Advisor below."
        )
    else:
        st.success(
            f"✅ **Within Safe Band:** Probability **{pred_prob*100:.1f}%** < threshold "
            f"**{threshold*100:.0f}%**. No evening-before overload alert triggered."
        )

    # --- Stretch Goal (+5 Bonus): Savings Advisor ---
    st.divider()
    st.subheader("🌿 Savings Advisor (What-If Retrofit Scenarios)")
    st.caption(
        "Counterfactual model estimates showing directional daily energy & overload-risk "
        "changes from efficiency upgrades (observational data — validate with an energy audit)."
    )

    scenarios = []

    def eval_scenario(label, overrides):
        sc_df = input_df.copy()
        for k, v in overrides.items():
            sc_df[k] = v
        e_new, p_new = predict_both(reg_model, clf_model, sc_df)
        saved_mwh = pred_energy - e_new
        pct_saved = (saved_mwh / pred_energy * 100.0) if pred_energy > 0 else 0.0
        cost_saved = saved_mwh * 1000.0 * tariff_inr_per_kwh
        scenarios.append({
            "Scenario": label,
            "New Energy (MWh)": round(e_new, 3),
            "Saved (MWh/day)": round(saved_mwh, 3),
            "Reduction (%)": round(pct_saved, 1),
            "Est. Saving (₹/day)": round(cost_saved, 0),
            "New Overload Risk (%)": round(p_new * 100, 1),
            "Risk Change (pp)": round((p_new - pred_prob) * 100, 1),
        })

    if insulation != "Good":
        eval_scenario(f"Upgrade Insulation ({insulation} → Good)", {"insulation": "Good"})
    if led_lighting_pct < 100:
        eval_scenario(f"Upgrade LED Lighting ({int(led_lighting_pct)}% → 100%)", {"led_lighting_pct": 100.0})
    if solar_panels == 0:
        eval_scenario("Install Solar Panels (No → Yes)", {"solar_panels": 1})

    combined_overrides = {"insulation": "Good", "led_lighting_pct": 100.0, "solar_panels": 1}
    if any(input_df.iloc[0][k] != v for k, v in combined_overrides.items()):
        eval_scenario("Combined Package (Good Insulation + 100% LED + Solar)", combined_overrides)

    if scenarios:
        sc_table = pd.DataFrame(scenarios)
        st.dataframe(sc_table, use_container_width=True, hide_index=True)

        chart_df = sc_table.set_index("Scenario")[["Saved (MWh/day)"]]
        st.bar_chart(chart_df)
    else:
        st.info("This building already has Good insulation, 100% LED lighting, and solar panels installed!")

# ---------------------------------------------------------------------------
# Tab 2: Embedded Model Card
# ---------------------------------------------------------------------------
with tab_card:
    card_path = ROOT / "MODEL_CARD.md"
    if card_path.exists():
        st.markdown(card_path.read_text(encoding="utf-8"))
    else:
        st.info("`MODEL_CARD.md` not found in the repository root.")
