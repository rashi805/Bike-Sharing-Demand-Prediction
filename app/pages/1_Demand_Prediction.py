"""Interactive, validated hourly bike-rental prediction page."""

from datetime import date

import pandas as pd
import streamlit as st

from app.common import (
    PROJECT_ROOT,
    get_dataset,
    get_metadata,
    get_model,
    show_data_error,
)
from src.prediction import predict_rentals

st.title("Demand prediction")
st.write(
    "Estimate one hour of bike rentals from a date, weather conditions, and operating status. "
    "The model learns historical associations; an estimate is not a guaranteed outcome."
)
if show_data_error():
    st.stop()

try:
    historical = get_dataset()
except (FileNotFoundError, ValueError, OSError):
    st.stop()
metadata = get_metadata()
if not metadata or not (PROJECT_ROOT / "artifacts" / "best_model.joblib").is_file():
    st.info("The trained model is not available yet. From the project folder run `python -m src.model_training`.")
    st.stop()

st.caption(f"Selected model: **{metadata['model_name']}** · trained on the earlier chronological training period.")
with st.form("prediction_form"):
    selected_date = st.date_input("Date", value=date(2018, 12, 1))
    hour = st.slider("Hour of day", min_value=0, max_value=23, value=8)
    first, second = st.columns(2)
    temperature = first.number_input("Temperature (°C)", min_value=-30.0, max_value=50.0, value=12.0, step=0.5)
    humidity = second.slider("Humidity (%)", min_value=0, max_value=100, value=55)
    wind = first.number_input("Wind speed (m/s)", min_value=0.0, max_value=20.0, value=1.5, step=0.1)
    visibility = second.slider("Visibility (10 m)", min_value=0, max_value=2000, value=1500, step=10)
    dew_point = first.number_input("Dew point temperature (°C)", min_value=-40.0, max_value=40.0, value=5.0, step=0.5)
    solar = second.number_input("Solar radiation (MJ/m²)", min_value=0.0, max_value=5.0, value=0.0, step=0.05)
    rainfall = first.number_input("Rainfall (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
    snowfall = second.number_input("Snowfall (cm)", min_value=0.0, max_value=50.0, value=0.0, step=0.1)
    season = first.selectbox("Season", ["Spring", "Summer", "Autumn", "Winter"], index=3)
    holiday = second.selectbox("Holiday", ["No Holiday", "Holiday"])
    functioning = first.selectbox("Functioning day", ["Yes", "No"])
    submitted = st.form_submit_button("Predict bike demand", type="primary", use_container_width=True)

if submitted:
    payload = {
        "date": pd.Timestamp(selected_date),
        "hour": hour,
        "temperature_c": temperature,
        "humidity_percent": humidity,
        "wind_speed_mps": wind,
        "visibility_10m": visibility,
        "dew_point_temperature_c": dew_point,
        "solar_radiation_mj_m2": solar,
        "rainfall_mm": rainfall,
        "snowfall_cm": snowfall,
        "seasons": season,
        "holiday": holiday,
        "functioning_day": functioning,
    }
    try:
        predicted = predict_rentals(get_model(), payload)
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        st.error(f"Prediction could not be generated: {exc}")
    else:
        st.success(f"Estimated hourly rentals: **{predicted:,} bikes**")
        st.caption(
            "The estimate is a non-negative rounded model output. "
            "When the selected day is not functioning, the known dataset rule is enforced and the result is 0."
            if functioning == "No"
            else "This is a historical-data-based estimate and may differ from actual demand."
        )

with st.expander("Input ranges and source data"):
    st.write(
        f"The training dataset spans {historical['date'].min():%d %b %Y} to "
        f"{historical['date'].max():%d %b %Y}. Input ranges are broad operational validation limits; "
        "values outside the historical weather range may be less reliable."
    )
