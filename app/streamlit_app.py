"""Main navigation entry point for the bike-demand analytics dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
      background: #f3f7fa; border: 1px solid #dfe8ee;
      padding: 14px 16px; border-radius: 12px;
    }
    h1, h2, h3 {color: #17324d;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Bike Demand")
st.sidebar.caption("Seoul hourly rentals · 2017–2018")
pages = [
    st.Page("pages/0_Home.py", title="Home dashboard", default=True),
    st.Page("pages/1_Demand_Prediction.py", title="Demand prediction"),
    st.Page("pages/2_Data_Analysis.py", title="Data analysis"),
    st.Page("pages/3_Model_Performance.py", title="Model performance"),
    st.Page("pages/4_About_Project.py", title="About project"),
]
navigation = st.navigation(pages, position="sidebar", expanded=True)
navigation.run()
