"""Shared data, artifact loading, and chart helpers for Streamlit pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "SeoulBikeData.csv"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model.joblib"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
EVALUATION_PATH = PROJECT_ROOT / "reports" / "model_evaluation.json"


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load and validate the actual supplied dataset once per Streamlit session."""
    from src.data_preprocessing import load_dataset

    return load_dataset(DATA_PATH)


@st.cache_data(show_spinner=False)
def _read_json(path: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_metadata() -> dict[str, Any]:
    if not METADATA_PATH.is_file():
        return {}
    return _read_json(str(METADATA_PATH), METADATA_PATH.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def get_comparison() -> pd.DataFrame:
    if not COMPARISON_PATH.is_file():
        return pd.DataFrame()
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data(show_spinner=False)
def get_evaluation() -> dict[str, Any]:
    if not EVALUATION_PATH.is_file():
        return {}
    return _read_json(str(EVALUATION_PATH), EVALUATION_PATH.stat().st_mtime_ns)


@st.cache_resource(show_spinner=False)
def _load_cached_model(path: str, modified_ns: int) -> Any:
    del modified_ns
    from src.prediction import load_model

    return load_model(path)


def get_model() -> Any:
    if not MODEL_PATH.is_file():
        from src.prediction import load_model

        return load_model(MODEL_PATH)
    return _load_cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)


def show_data_error() -> bool:
    """Render a clear empty state if required source data is not available."""
    try:
        get_dataset()
        return False
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"Bike-sharing data could not be loaded: {exc}")
        return True


def add_calendar_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Create display-only calendar columns; no rental values are transformed."""
    result = frame.copy()
    result["weekday"] = result["date"].dt.day_name()
    result["month_name"] = result["date"].dt.strftime("%b")
    result["month_number"] = result["date"].dt.month
    return result


def metric_cards(metrics: dict[str, Any]) -> None:
    columns = st.columns(3)
    for column, (label, value) in zip(columns, metrics.items()):
        column.metric(label, value)


def line_chart(frame: pd.DataFrame, x: str, y: str, title: str, color: str | None = None) -> None:
    fig = px.line(
        frame,
        x=x,
        y=y,
        color=color,
        markers=True,
        title=title,
        color_discrete_sequence=["#247ba0", "#70c1b3", "#f3a712", "#d1495b"],
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=12, r=12, t=55, b=12),
        legend_title_text="",
        xaxis_title=x.replace("_", " ").title(),
        yaxis_title="Average rentals per hour",
    )
    st.plotly_chart(fig, use_container_width=True)


def bar_chart(frame: pd.DataFrame, x: str, y: str, title: str, color: str | None = None) -> None:
    fig = px.bar(
        frame,
        x=x,
        y=y,
        color=color,
        title=title,
        color_discrete_sequence=["#247ba0", "#70c1b3", "#f3a712", "#d1495b"],
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=12, r=12, t=55, b=12),
        legend_title_text="",
        xaxis_title=x.replace("_", " ").title(),
        yaxis_title="Average rentals per hour",
    )
    st.plotly_chart(fig, use_container_width=True)
