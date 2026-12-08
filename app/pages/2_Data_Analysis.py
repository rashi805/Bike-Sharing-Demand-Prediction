"""Interactive exploratory views over the supplied Seoul hourly dataset."""

import plotly.express as px
import pandas as pd
import streamlit as st

from app.common import add_calendar_columns, bar_chart, get_dataset, line_chart, show_data_error

st.title("Data analysis")
st.write("Explore observed hourly rentals and their relationships with time, weather, and operating context.")
if show_data_error():
    st.stop()
frame = add_calendar_columns(get_dataset())
with st.sidebar:
    st.subheader("Analysis filters")
    seasons = st.multiselect("Season", sorted(frame["seasons"].unique()), default=sorted(frame["seasons"].unique()))
    holidays = st.multiselect("Holiday status", sorted(frame["holiday"].unique()), default=sorted(frame["holiday"].unique()))
    min_date = frame["date"].min().date()
    max_date = frame["date"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
filtered = frame[frame["seasons"].isin(seasons) & frame["holiday"].isin(holidays)].copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = (pd.Timestamp(value) for value in date_range)
    filtered = filtered[filtered["date"].between(start_date, end_date)]
elif date_range:
    filtered = filtered[filtered["date"].dt.date == date_range]
if filtered.empty:
    st.info("No observations match the selected filters. Expand the date range or choose more categories.")
    st.stop()
st.caption(f"{len(filtered):,} of {len(frame):,} hourly observations")

hourly = filtered.groupby("hour", as_index=False)["rented_bike_count"].mean()
bar_chart(hourly, "hour", "rented_bike_count", "Average rentals by hour")
seasonal = filtered.groupby("seasons", as_index=False)["rented_bike_count"].mean()
bar_chart(seasonal, "seasons", "rented_bike_count", "Average rentals by season")
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday = filtered.groupby("weekday", as_index=False)["rented_bike_count"].mean()
weekday["weekday"] = weekday["weekday"].astype("category").cat.set_categories(weekday_order, ordered=True)
weekday = weekday.sort_values("weekday")
bar_chart(weekday, "weekday", "rented_bike_count", "Average rentals by weekday")

monthly = (
    filtered.groupby(["month_number", "month_name"], as_index=False)["rented_bike_count"]
    .mean()
    .sort_values("month_number")
)
line_chart(monthly, "month_name", "rented_bike_count", "Monthly average hourly rentals")

st.subheader("Weather relationships")
col1, col2 = st.columns(2)
with col1:
    fig = px.scatter(filtered, x="temperature_c", y="rented_bike_count", opacity=0.4, title="Temperature vs. rentals")
    st.plotly_chart(fig, use_container_width=True)
with col2:
    fig = px.scatter(filtered, x="humidity_percent", y="rented_bike_count", opacity=0.4, title="Humidity vs. rentals")
    st.plotly_chart(fig, use_container_width=True)
col1, col2 = st.columns(2)
with col1:
    fig = px.scatter(filtered, x="rainfall_mm", y="rented_bike_count", opacity=0.4, title="Rainfall vs. rentals")
    st.plotly_chart(fig, use_container_width=True)
with col2:
    holiday_summary = filtered.groupby("holiday", as_index=False)["rented_bike_count"].mean()
    bar_chart(holiday_summary, "holiday", "rented_bike_count", "Average rentals: holiday vs. non-holiday")
