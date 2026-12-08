"""Holdout evaluation, time-series validation, and residual diagnostics."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from app.common import EVALUATION_PATH, PROJECT_ROOT, get_comparison, get_evaluation, get_metadata

st.title("Model performance")
st.write(
    "Models are ranked using expanding-window time-series cross-validation on the earlier training period. "
    "The later chronological test period was held out and evaluated after model selection."
)
evaluation = get_evaluation()
metadata = get_metadata()
comparison = get_comparison()
if not evaluation or comparison.empty:
    st.info("Evaluation reports are not available. Run `python -m src.model_training` from the project folder.")
    st.stop()
metrics = evaluation["untouched_chronological_test_metrics"]
st.subheader(metadata["model_name"])
columns = st.columns(3)
columns[0].metric("MAE · rentals", f"{metrics['mae']:.1f}")
columns[1].metric("RMSE · rentals", f"{metrics['rmse']:.1f}")
columns[2].metric("R²", f"{metrics['r2']:.3f}")
period = evaluation["test_period"]
st.caption(
    f"Untouched test period: {period['start'][:10]} to {period['end'][:10]} · "
    f"{period['records']:,} hourly observations. R² is not accuracy and can be negative."
)
st.subheader("Model comparison")
st.dataframe(
    comparison.rename(
        columns={
            "model": "Model",
            "cv_mae": "CV MAE",
            "cv_rmse": "CV RMSE",
            "cv_r2": "CV R²",
            "test_mae": "Test MAE",
            "test_rmse": "Test RMSE",
            "test_r2": "Test R²",
        }
    ).round(3),
    use_container_width=True,
    hide_index=True,
)
fig = px.bar(comparison.sort_values("cv_mae"), x="cv_mae", y="model", orientation="h", title="Training CV MAE (lower is better)")
fig.update_layout(xaxis_title="CV MAE (rentals)", yaxis_title="Model")
st.plotly_chart(fig, use_container_width=True)

figure_dir = PROJECT_ROOT / "reports" / "figures"
for title, filename in [
    ("Actual versus predicted rentals", "actual_vs_predicted.png"),
    ("Holdout residuals", "residuals.png"),
    ("Residual distribution", "residual_distribution.png"),
    ("Selected model feature importance", "feature_importance.png"),
]:
    image = figure_dir / filename
    if image.is_file():
        st.subheader(title)
        if filename == "feature_importance.png" and metadata.get("feature_importance_model"):
            st.caption(
                f"Built-in split importance for {metadata['feature_importance_model']} "
                "(the model with the lowest training-validation MAE among estimators that expose this measure). "
                "The selected model is not changed by this explanatory chart."
            )
        st.image(str(image), use_container_width=True)
with st.expander("Metric interpretation and limitations"):
    for metric, explanation in evaluation.get("metric_notes", {}).items():
        st.markdown(f"- **{metric.upper()}** — {explanation}")
    st.write(
        "This holdout covers one late portion of a single year. Weather and calendar patterns can shift; "
        "no confidence interval or causal effect is established. R² describes fit relative to a mean baseline, "
        "not a proportion of predictions guaranteed to be correct."
    )
