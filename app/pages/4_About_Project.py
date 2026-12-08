"""Project background, workflow, dataset, limitations, and student details."""

import streamlit as st

from app.common import get_dataset, get_metadata, show_data_error

st.title("About the project")
st.write(
    "Bike Sharing Demand Prediction is a supervised regression project that estimates the number of "
    "bicycles rented during an hour from time, weather, season, holiday, and operating-day information."
)
st.header("Problem and objectives")
st.write(
    "Bike-sharing operators need to anticipate demand to reduce shortages and avoid leaving excess bicycles "
    "unused. The goals are to validate the supplied hourly dataset, compare reproducible regression models, "
    "evaluate them on a later chronological holdout, and provide an interactive estimate."
)
st.header("Dataset")
if show_data_error():
    st.stop()
frame = get_dataset()
st.write(
    f"The supplied Seoul dataset contains **{len(frame):,} hourly observations** and **{frame.shape[1]} columns**, "
    f"covering **{frame['date'].min():%d %b %Y}–{frame['date'].max():%d %b %Y}**. "
    "Inputs are time, temperature, humidity, wind, visibility, dew point, solar radiation, rain, snow, "
    "season, holiday, and functioning-day status; the target is rented-bike count."
)
st.info("The source dataset contains no station locations, geographic coordinates, or event information; these are not model inputs.")
st.header("Workflow and technologies")
st.markdown(
    """
    1. Load and validate the supplied CSV, including its Windows-1252 header encoding.
    2. Derive calendar and cyclical features; fit imputers and one-hot encoding inside each model pipeline.
    3. Compare a mean dummy baseline and five regression estimators.
    4. Select using expanding-window time-series validation on the earlier training portion.
    5. Report regression metrics on the untouched later test portion and save the selected training-only model.
    6. Use Streamlit pages to inspect data, compare results, and estimate hourly demand.

    **Technologies:** Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter Notebook, Git.
    """
)
st.header("Model evaluation")
metadata = get_metadata()
if metadata:
    st.write(
        f"Selected model: **{metadata['model_name']}**. Training observations: "
        f"{metadata['training_period']['records']:,}; test observations: "
        f"{metadata['test_period']['records']:,}. The model uses a chronological split and is not trained on the test period."
    )
st.header("Limitations and future work")
st.write(
    "This model reflects one year of one-city historical data and cannot guarantee demand. It does not use station-level "
    "availability, location, local events, or live weather. Validation of the input ranges does not guarantee future "
    "accuracy. Future work could add appropriate licensed multi-year data, station information, drift monitoring, and "
    "forecast intervals after independent validation."
)
st.header("Student details")
st.markdown(
    """
    - **Student:** Rashi Mishra
    - **College:** GH Raisoni College of Engineering and Management, Nagpur
    - **Program:** VOIS Internship Project
    """
)
