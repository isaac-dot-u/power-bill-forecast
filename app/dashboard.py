"""
Streamlit dashboard: shows the latest price forecast and recommends the
cheapest time to run your appliances.

Run with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
from src.features.build_features import FEATURE_COLUMNS, build_feature_table
from src.optimizer.schedule_optimizer import Appliance, recommend_schedule, slot_to_clock

st.set_page_config(page_title="Energy Price Optimizer", layout="wide")
st.title("⚡ Half-Hourly Electricity Price Forecast & Optimizer")


@st.cache_resource
def load_model():
    path = config.MODELS_DIR / "sklearn_gbr.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_recent_features():
    path = config.PROCESSED_DATA_DIR / "features.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


model = load_model()
features_df = load_recent_features()

if model is None or features_df is None:
    st.warning(
        "No trained model / processed data found yet. Run the pipeline first:\n\n"
        "```\npython -m src.data.fetch_octopus\npython -m src.data.fetch_weather\n"
        "python -m src.data.build_dataset\npython -m src.features.build_features\n"
        "python -m src.models.train_sklearn\n```"
    )
    st.stop()

# --- Forecast the next 48 slots using the most recent feature rows as a stand-in
# for "tomorrow" (in production you'd build features from tomorrow's known
# calendar/weather-forecast values; this keeps the demo self-contained). ---
recent = features_df.tail(config.SLOTS_PER_DAY).copy()
predicted_prices = model.predict(recent[FEATURE_COLUMNS]).astype(float)
slots = np.arange(config.SLOTS_PER_DAY)
clock_labels = [slot_to_clock(s) for s in slots]

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Forecasted price — next 24h")
    chart_df = pd.DataFrame({"time": clock_labels, "price (p/kWh)": predicted_prices})
    st.line_chart(chart_df.set_index("time"))

    cheapest_idx = int(np.argmin(predicted_prices))
    priciest_idx = int(np.argmax(predicted_prices))
    st.caption(
        f"Cheapest slot: **{clock_labels[cheapest_idx]}** at {predicted_prices[cheapest_idx]:.1f}p/kWh · "
        f"Priciest slot: **{clock_labels[priciest_idx]}** at {predicted_prices[priciest_idx]:.1f}p/kWh"
    )

with col2:
    st.subheader("Plan an appliance run")
    name = st.text_input("Appliance name", value="Dishwasher")
    duration = st.slider("Duration (minutes)", 30, 480, 90, step=30)
    window = st.slider("Allowed time window (slot index, 0=00:00)", 0, 47, (0, 47))

    if st.button("Find cheapest time"):
        appliance = Appliance(name=name, duration_minutes=duration, earliest_slot=window[0], latest_slot=window[1])
        rec = recommend_schedule(predicted_prices, [appliance])[0]
        st.success(
            f"Run **{name}** from **{slot_to_clock(rec.start_slot)}** to "
            f"**{slot_to_clock(rec.end_slot + 1)}** — avg {rec.avg_price_p_per_kwh}p/kWh"
        )

st.divider()
st.subheader("Multi-appliance schedule (dishwasher + EV charge, example)")
example_appliances = [
    Appliance("Dishwasher", duration_minutes=90, latest_slot=47),
    Appliance("EV Charger", duration_minutes=180, latest_slot=47),
]
schedule = recommend_schedule(predicted_prices, example_appliances)
schedule_df = pd.DataFrame([
    {
        "Appliance": r.appliance,
        "Start": slot_to_clock(r.start_slot),
        "End": slot_to_clock(r.end_slot + 1),
        "Avg price (p/kWh)": r.avg_price_p_per_kwh,
    }
    for r in schedule
])
st.table(schedule_df)
