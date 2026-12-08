"""Build the reproducible, end-to-end EDA Jupyter notebook."""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


CELLS = [
    new_markdown_cell(
        """# Seoul Bike Sharing Demand: Exploratory Data Analysis

## Introduction and problem statement
This notebook investigates hourly Seoul public-bike rentals and the relationship between rental demand, calendar context, weather, and operating-day status. The goal is to support a reproducible supervised-regression workflow—not to claim guaranteed future demand.

## Business understanding
Operators need to anticipate changes in hourly demand to help balance bicycle availability. This historical dataset supports exploration of seasonal and hourly patterns. It has no station identifiers, location, or local-event features; this analysis and model do not invent them.

## Dataset description
The supplied source covers 1 December 2017 through 30 November 2018. It contains the target `Rented Bike Count`, hour, nine weather measurements, season, holiday, and functioning-day status (14 columns total). Dates are supplied in day/month/year format; the original headers contain a degree symbol that may be decoded as Windows-1252."""
    ),
    new_code_cell(
        """from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / "data" / "SeoulBikeData.csv").is_file():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data_preprocessing import load_dataset, TARGET_COLUMN
from src.feature_engineering import build_features

FIGURES = ROOT / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 30)
print("Project root:", ROOT)"""
    ),
    new_markdown_cell("## Dataset loading and data quality checks"),
    new_code_cell(
        """data_path = ROOT / "data" / "SeoulBikeData.csv"
df = load_dataset(data_path)
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())
print("Columns:", df.columns.tolist())
display(df.dtypes.rename("dtype").to_frame())
display(df.head())"""
    ),
    new_code_cell(
        """daily_hours = df.groupby("date")["hour"].agg(["count", "nunique", "min", "max"])
expected_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
complete_days = (
    daily_hours["count"].eq(24)
    & daily_hours["nunique"].eq(24)
    & daily_hours["min"].eq(0)
    & daily_hours["max"].eq(23)
)
quality = {
    "rows": len(df),
    "columns": df.shape[1],
    "missing_values": df.isna().sum().to_dict(),
    "duplicate_rows": int(df.duplicated().sum()),
    "duplicate_date_hour": int(df.duplicated(["date", "hour"]).sum()),
    "unique_dates": int(df["date"].nunique()),
    "expected_calendar_dates": len(expected_dates),
    "dates_with_24_unique_hours": int(complete_days.sum()),
    "missing_dates": expected_dates.difference(daily_hours.index).strftime("%Y-%m-%d").tolist(),
}
display(pd.Series(quality, dtype=object).to_frame("observed"))
print("All dates complete:", bool(complete_days.all()))"""
    ),
    new_markdown_cell("## Descriptive statistics and target distribution"),
    new_code_cell(
        """display(df.describe(include="all").T)
print("Total recorded rentals:", int(df[TARGET_COLUMN].sum()))
print("Functioning-day values:", df.groupby("functioning_day")[TARGET_COLUMN].agg(["count", "mean", "sum"]))

fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(df[TARGET_COLUMN], bins=45, kde=True, ax=ax, color="#247ba0")
ax.set(title="Hourly bike-rental demand distribution", xlabel="Rented bikes per hour", ylabel="Hours")
fig.tight_layout()
fig.savefig(FIGURES / "hourly_demand_distribution.png", dpi=150)
plt.show()"""
    ),
    new_markdown_cell("## Hourly, weekday, monthly, and seasonal demand"),
    new_code_cell(
        """df["weekday"] = df["date"].dt.day_name()
df["month_number"] = df["date"].dt.month
df["month_name"] = df["date"].dt.strftime("%b")
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def save_bar(summary, x, title, filename, xlabel):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=summary, x=x, y=TARGET_COLUMN, ax=ax, color="#247ba0")
    ax.set(title=title, xlabel=xlabel, ylabel="Average rentals per hour")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.show()

hourly = df.groupby("hour", as_index=False)[TARGET_COLUMN].mean()
save_bar(hourly, "hour", "Average rentals by hour of day", "average_rentals_by_hour.png", "Hour")
weekday = df.groupby("weekday", as_index=False)[TARGET_COLUMN].mean()
weekday["weekday"] = pd.Categorical(weekday["weekday"], categories=weekday_order, ordered=True)
weekday = weekday.sort_values("weekday")
save_bar(weekday, "weekday", "Average rentals by weekday", "rentals_by_weekday.png", "Day")
monthly = df.groupby(["month_number", "month_name"], as_index=False)[TARGET_COLUMN].mean().sort_values("month_number")
fig, ax = plt.subplots(figsize=(9, 5))
sns.lineplot(data=monthly, x="month_name", y=TARGET_COLUMN, marker="o", ax=ax, color="#247ba0")
ax.set(title="Average hourly rentals by month", xlabel="Month", ylabel="Average rentals per hour")
fig.tight_layout()
fig.savefig(FIGURES / "monthly_demand.png", dpi=150)
plt.show()
season_order = ["Spring", "Summer", "Autumn", "Winter"]
seasonal = df.groupby("seasons", as_index=False)[TARGET_COLUMN].mean()
seasonal["seasons"] = pd.Categorical(seasonal["seasons"], categories=season_order, ordered=True)
seasonal = seasonal.sort_values("seasons")
save_bar(seasonal, "seasons", "Average rentals by season", "rentals_by_season.png", "Season")
display(hourly.sort_values(TARGET_COLUMN, ascending=False).head(5))"""
    ),
    new_markdown_cell("## Holiday and functioning-day demand"),
    new_code_cell(
        """holiday_summary = df.groupby("holiday", as_index=False)[TARGET_COLUMN].mean()
save_bar(holiday_summary, "holiday", "Average rentals: holiday vs non-holiday", "holiday_comparison.png", "Holiday status")
functioning_summary = df.groupby("functioning_day", as_index=False)[TARGET_COLUMN].mean()
save_bar(functioning_summary, "functioning_day", "Average rentals by functioning-day status", "functioning_day_comparison.png", "Functioning day")
print("Observed non-functioning-day rentals are zero:", bool((df.loc[df["functioning_day"] == "No", TARGET_COLUMN] == 0).all()))"""
    ),
    new_markdown_cell("## Weather conditions and rental demand"),
    new_code_cell(
        """weather = [
    ("temperature_c", "Temperature (°C)", "temperature_vs_rentals.png"),
    ("humidity_percent", "Humidity (%)", "humidity_vs_rentals.png"),
    ("wind_speed_mps", "Wind speed (m/s)", "wind_speed_vs_rentals.png"),
    ("rainfall_mm", "Rainfall (mm)", "rainfall_vs_rentals.png"),
    ("snowfall_cm", "Snowfall (cm)", "snowfall_vs_rentals.png"),
    ("solar_radiation_mj_m2", "Solar radiation (MJ/m²)", "solar_radiation_vs_rentals.png"),
]
for column, label, filename in weather:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x=column, y=TARGET_COLUMN, alpha=0.28, s=15, ax=ax, color="#247ba0")
    ax.set(title=f"{label} vs hourly rentals", xlabel=label, ylabel="Rentals per hour")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.show()"""
    ),
    new_markdown_cell("## Correlation analysis"),
    new_code_cell(
        """numeric = df.select_dtypes(include="number")
corr = numeric.corr()
fig, ax = plt.subplots(figsize=(11, 8))
sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
ax.set_title("Correlation among numeric measurements")
fig.tight_layout()
fig.savefig(FIGURES / "correlation_heatmap.png", dpi=150)
plt.show()
display(corr[TARGET_COLUMN].sort_values(ascending=False).to_frame("correlation with rentals"))"""
    ),
    new_markdown_cell("## Outlier analysis"),
    new_code_cell(
        """outlier_rows = []
for column in [TARGET_COLUMN, "temperature_c", "humidity_percent", "wind_speed_mps",
               "visibility_10m", "solar_radiation_mj_m2", "rainfall_mm", "snowfall_cm"]:
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_rows.append({
        "feature": column,
        "lower_iqr_fence": lower,
        "upper_iqr_fence": upper,
        "outside_fence": int(((df[column] < lower) | (df[column] > upper)).sum()),
        "minimum": df[column].min(),
        "maximum": df[column].max(),
    })
display(pd.DataFrame(outlier_rows).set_index("feature"))
print("IQR fences flag unusual values for investigation; they do not prove data errors. Valid weather extremes are retained.")"""
    ),
    new_markdown_cell("## Key observations and conclusions"),
    new_code_cell(
        """peak_hour = int(hourly.loc[hourly[TARGET_COLUMN].idxmax(), "hour"])
strongest_season = str(seasonal.loc[seasonal[TARGET_COLUMN].idxmax(), "seasons"])
temperature_corr = float(df["temperature_c"].corr(df[TARGET_COLUMN]))
humidity_corr = float(df["humidity_percent"].corr(df[TARGET_COLUMN]))
print(f"Observed highest average-demand hour: {peak_hour:02d}:00.")
print(f"Observed highest average-demand season: {strongest_season}.")
print(f"Pearson correlations in this dataset — temperature: {temperature_corr:.3f}; humidity: {humidity_corr:.3f}.")
print("These are descriptive associations, not causal effects. Full-year metrics can mask weather, calendar, and operating-condition differences.")"""
    ),
    new_markdown_cell(
        """## Regression outputs: actual vs predicted and model comparison
The final pipeline is selected by chronological expanding-window cross-validation on the training portion only. The report's later chronological holdout is not used to select the model. If the generated artifacts are absent, this cell trains them using the project pipeline."""
    ),
    new_code_cell(
        """metadata_path = ROOT / "artifacts" / "model_metadata.json"
model_path = ROOT / "artifacts" / "best_model.joblib"
comparison_path = ROOT / "reports" / "model_comparison.csv"
if not (metadata_path.is_file() and model_path.is_file() and comparison_path.is_file()):
    from src.model_training import run_training
    run_training(project_root=ROOT)

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
comparison = pd.read_csv(comparison_path)
pipeline = joblib.load(model_path)
split_at = metadata["training_period"]["records"]
test = df.sort_values(["date", "hour"], kind="stable").iloc[split_at:].copy()
actual = test[TARGET_COLUMN].to_numpy()
predicted = pipeline.predict(build_features(test))
residuals = actual - predicted

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(actual, predicted, alpha=0.28, s=12, color="#247ba0")
limit = max(float(actual.max()), float(predicted.max()))
ax.plot([0, limit], [0, limit], "--", color="#d1495b", label="Ideal prediction")
ax.set(title="Chronological holdout: actual vs predicted", xlabel="Actual rentals", ylabel="Predicted rentals")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "actual_vs_predicted.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(predicted, residuals, alpha=0.28, s=12, color="#247ba0")
ax.axhline(0, color="#d1495b", linestyle="--")
ax.set(title="Holdout residuals", xlabel="Predicted rentals", ylabel="Actual - predicted")
fig.tight_layout()
fig.savefig(FIGURES / "residuals.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(residuals, bins=40, kde=True, ax=ax, color="#247ba0")
ax.set(title="Holdout residual distribution", xlabel="Actual - predicted rentals")
fig.tight_layout()
fig.savefig(FIGURES / "residual_distribution.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(9, 5))
ranked = comparison.sort_values("cv_mae", ascending=True)
sns.barplot(data=ranked, x="cv_mae", y="model", ax=ax, color="#247ba0")
ax.set(title="Model comparison by training time-series CV MAE", xlabel="Validation MAE (rentals)", ylabel="")
fig.tight_layout()
fig.savefig(FIGURES / "model_comparison.png", dpi=150)
plt.show()
print("Selected model:", metadata["model_name"])
print("Chronological holdout metrics:", metadata["evaluation_metrics"])
display(comparison.round(3))"""
    ),
    new_markdown_cell(
        """### Metric interpretation
MAE and RMSE are measured in rentals per hour; RMSE penalizes larger misses more strongly. MSE is in squared rentals. R² compares the model with a constant-mean baseline, can be negative, and is not classification accuracy or a guarantee. A single-year, single-city holdout does not establish future performance under changing conditions."""
    ),
]


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "notebooks" / "Seoul_Bike_Sharing_Demand_Analysis.ipynb"
    notebook = new_notebook(cells=CELLS, metadata={"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }})
    notebook["nbformat"] = 4
    notebook["nbformat_minor"] = 5
    nbformat.write(notebook, output)
    print(f"Created {output}")


if __name__ == "__main__":
    main()
