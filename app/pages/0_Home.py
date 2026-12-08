"""Home dashboard with actual dataset and held-out model results."""

import plotly.express as px
import streamlit as st

from app.common import (
    add_calendar_columns,
    get_dataset,
    get_metadata,
    line_chart,
    show_data_error,
)

st.title("Bike Sharing Demand Prediction")
st.write(
    "Explore hourly Seoul bike rentals and estimate demand from weather, calendar, and operating-day information."
)
if show_data_error():
    st.stop()
frame = add_calendar_columns(get_dataset())
metadata = get_metadata()
columns = st.columns(3)
columns[0].metric("Hourly observations", f"{len(frame):,}")
columns[1].metric("Total recorded rentals", f"{int(frame['rented_bike_count'].sum()):,}")
columns[2].metric("Mean rentals / hour", f"{frame['rented_bike_count'].mean():,.1f}")
details = st.columns(2)
details[0].metric("Maximum hourly rentals", f"{int(frame['rented_bike_count'].max()):,}")
details[1].metric("Selected model", metadata.get("model_name", "Not trained"))
if metadata:
    metrics = metadata["evaluation_metrics"]
    st.caption(
        f"Untouched chronological test · MAE {metrics['mae']:.1f} rentals · "
        f"RMSE {metrics['rmse']:.1f} rentals · R² {metrics['r2']:.3f}. "
        "Regression metrics are not classification accuracy."
    )
else:
    st.info("Model evaluation is not available. Run `python -m src.model_training` to train the regressors.")

st.subheader("Observed rental patterns")
hourly = frame.groupby("hour", as_index=False)["rented_bike_count"].mean()
line_chart(hourly, "hour", "rented_bike_count", "Average observed rentals by hour")
seasonal = (
    frame.groupby("seasons", as_index=False)["rented_bike_count"]
    .mean()
    .sort_values("rented_bike_count", ascending=False)
)
fig = px.bar(
    seasonal,
    x="seasons",
    y="rented_bike_count",
    title="Average observed rentals by season",
    color="seasons",
    color_discrete_sequence=["#247ba0", "#70c1b3", "#f3a712", "#d1495b"],
)
fig.update_layout(template="plotly_white", showlegend=False, xaxis_title="Season", yaxis_title="Average rentals per hour")
st.plotly_chart(fig, use_container_width=True)
monthly = frame.groupby(["month_number", "month_name"], as_index=False)["rented_bike_count"].mean()
monthly = monthly.sort_values("month_number")
line_chart(monthly, "month_name", "rented_bike_count", "Monthly average hourly demand")

st.subheader("Project overview")
st.write(
    f"The supplied dataset contains {len(frame):,} hourly observations from "
    f"{frame['date'].min():%d %B %Y} to {frame['date'].max():%d %B %Y}. "
    "The later chronological test period is kept outside model fitting; see Model performance for all regression metrics."
)
st.info(
    "Use the sidebar to submit a weather and calendar scenario, filter historical patterns, "
    "inspect holdout diagnostics, or read the project methodology."
)
