"""Shared feature construction for model fitting and interactive predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_preprocessing import (
    CATEGORICAL_COLUMNS,
    DATE_COLUMN,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
)

ENGINEERED_COLUMNS = (
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "day_of_week_sin",
    "day_of_week_cos",
)
MODEL_FEATURES = (*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, *ENGINEERED_COLUMNS)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one deterministic, target-free feature row per supplied observation."""
    required = {DATE_COLUMN, *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {missing}.")
    raw_dates = frame[DATE_COLUMN]
    if pd.api.types.is_datetime64_any_dtype(raw_dates):
        dates = pd.to_datetime(raw_dates, errors="raise")
    else:
        dates = pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")
        unparsed = dates.isna()
        if unparsed.any():
            dates.loc[unparsed] = pd.to_datetime(
                raw_dates.loc[unparsed], format="ISO8601", errors="coerce"
            )
        if dates.isna().any():
            raise ValueError("Dates must be valid day/month/year or ISO-8601 values.")
    hour = pd.to_numeric(frame["hour"], errors="raise").astype(float)
    month = dates.dt.month.astype(float)
    day_of_week = dates.dt.dayofweek.astype(float)
    features = frame.loc[:, [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]].copy()
    features["year"] = dates.dt.year
    features["month"] = dates.dt.month
    features["day"] = dates.dt.day
    features["day_of_week"] = dates.dt.dayofweek
    features["day_of_year"] = dates.dt.dayofyear
    features["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype(int)
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    features["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    features["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    features["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    engineered = features.loc[:, MODEL_FEATURES]
    if TARGET_COLUMN in engineered.columns:
        raise ValueError("The rental-count target must never be included in model features.")
    return engineered
