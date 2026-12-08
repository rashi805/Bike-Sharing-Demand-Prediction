# Bike Sharing Demand Prediction

**VOIS Internship Project · Supervised regression · Hourly demand forecasting**

## Introduction

This project uses the supplied Seoul bike-sharing dataset to estimate the number of bicycles rented in an hour from calendar, weather, season, holiday, and functioning-day information. It includes a reproducible training pipeline, an exploratory notebook, a five-page Streamlit dashboard, automated tests, reports, and a completed copy of the supplied seven-slide presentation template.

## Problem statement and objectives

Hourly rental demand changes with time and weather. Insufficient bicycles can leave riders without a ride; excess bicycles can remain unused. This project aims to:

- Validate the supplied hourly data and its day-first dates.
- Explore demand patterns over time, seasons, holidays, and weather.
- Compare regression models using chronological validation.
- Report genuine holdout regression metrics.
- Provide an interactive, non-guaranteed demand estimate.

## Dataset

The primary dataset is the supplied `data/SeoulBikeData.csv`. It contains 8,760 hourly records, 14 columns, and 365 dates from **1 December 2017 through 30 November 2018**. Independent checks found 24 distinct hourly observations on each date, no missing values, no duplicate rows, and no duplicate date-hour pairs. The target has a mean of **704.6** rentals per hour, a median of **504.5**, a maximum of **3,556**, and **6,172,314** rentals in total. The CSV headers include a degree symbol; the loader explicitly handles its Windows-1252/UTF-8 representations. Dates are parsed using day/month/year format.

The target is `Rented Bike Count`. Features include hour, temperature, humidity, wind speed, visibility, dew-point temperature, solar radiation, rainfall, snowfall, season, holiday, and functioning-day status. The dataset does not contain station identifiers, location, or event information; these are not model inputs. The supplied data shows zero recorded rentals on non-functioning days, so inference enforces that rule.

Actual descriptive statistics, data-quality results, and evaluated metrics are generated from the supplied data and saved in [`reports/data_quality_report.json`](reports/data_quality_report.json), [`reports/model_comparison.csv`](reports/model_comparison.csv), and [`reports/model_evaluation.json`](reports/model_evaluation.json).

## Technologies

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter, pytest, python-pptx, and Git.

## Architecture and folder structure

```text
Seoul-Bike-Sharing-Demand-Prediction/
├── 1776241192-P4-Bike Sharing Demand Prediction.csv  # preserved source copy
├── 1776165716-1730262489-1729507042-DIY Project ppt template - Copy.pptx
├── app/
│   ├── streamlit_app.py
│   ├── common.py
│   └── pages/                 # Prediction, analysis, performance, about
├── data/SeoulBikeData.csv
├── notebooks/
│   └── Seoul_Bike_Sharing_Demand_Analysis.ipynb
├── src/                       # Validation, features, training, metrics, inference
├── artifacts/                 # Training-only fitted model and metadata
├── reports/
│   ├── figures/
│   ├── data_quality_report.json
│   ├── model_comparison.csv
│   ├── model_evaluation.json
│   └── testing_report.md
├── presentation/
│   ├── DIY Project ppt template - Copy.pptx
│   ├── Bike_Sharing_Demand_Prediction.pptx
│   └── Bike_Sharing_Demand_Prediction.pdf
├── screenshots/               # Genuine screenshots only, when captured
├── tests/test_project.py
├── scripts/                   # Notebook and presentation builders
├── .streamlit/config.toml
├── requirements.txt
├── run_project.bat
└── README.md
```

The original supplied CSV and presentation are preserved in the project root and copied into their relevant working folders. The separate Cognitive Wellbeing dataset in the parent workspace is not used.

## Installation and environment

Python 3.10 or newer is recommended. From this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train models and evaluate

```powershell
python -m src.model_training
```

The six estimators are a mean `DummyRegressor`, Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and HistGradientBoosting regressors. The data are sorted by date and hour and divided chronologically: the first 80% is training; the final 20% is an untouched test period. Expanding-window `TimeSeriesSplit` validation on the training period selects the model by mean validation MAE. Test metrics are then reported for the model comparison without selecting a winner from test scores.

The selected scikit-learn pipeline, fitted only on the training portion, is saved as `artifacts/best_model.joblib`. Its metadata records the actual split dates, model, input features, and evaluated metrics. The reports include MAE, MSE, RMSE, and R². These are regression measures—not classification accuracy. RMSE emphasizes larger errors, while R² is relative to a mean baseline and can be negative.

## Notebook

Open the exploratory analysis from the project directory:

```powershell
jupyter notebook notebooks/Seoul_Bike_Sharing_Demand_Analysis.ipynb
```

Run all cells in order. The notebook checks data quality; summarizes missing values, duplicates, categories, numeric distributions, and outliers; explores hourly, weekday, monthly, seasonal, holiday, functioning-day, and weather patterns; produces the required figures; and displays actual-versus-predicted and model-comparison results. If model reports do not exist yet, its evaluation cell runs the project training pipeline.

## Run the Streamlit application

Launch the application from the project directory:

```powershell
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501**. On Windows, `run_project.bat` checks the Python environment and dependencies, trains the model if necessary, and starts the dashboard.

The application has Home, Demand prediction, Data analysis, Model performance, and About pages. The prediction workflow validates one hourly input row, builds the same time and cyclical features as training, applies the saved pipeline, rounds the result to a non-negative integer, and returns zero for a non-functioning day. Predictions are estimates, not guarantees.

## Evaluation results

The training-only CV MAE selected **HistGradientBoosting Regressor**. Training used 7,008 records through **18 September 2018 23:00**; the untouched chronological test contains 1,752 records from **19 September through 30 November 2018**.

| Model | Training CV MAE | Holdout MAE | Holdout RMSE | Holdout R² |
|---|---:|---:|---:|---:|
| HistGradientBoosting Regressor (selected) | 321.0 | 194.1 | 268.5 | 0.808 |
| Random Forest Regressor | 323.6 | 217.9 | 302.6 | 0.757 |
| Gradient Boosting Regressor | 349.4 | 278.8 | 384.3 | 0.607 |
| Decision Tree Regressor | 353.3 | 283.1 | 419.8 | 0.531 |
| Linear Regression | 491.7 | 818.8 | 940.1 | -1.349 |
| Dummy Regressor | 573.2 | 501.0 | 616.8 | -0.011 |

Metrics are calculated from the executed pipeline; selection uses CV MAE, not test-set scores. The complete comparison includes MSE, RMSE, and R² for both validation and holdout. R² is not accuracy and can be negative.

## Screenshots

The following full-page images were captured from the running local Streamlit app:

![Home dashboard](screenshots/01_home_dashboard.png)
![Demand prediction input](screenshots/02_prediction_input.png)
![Demand prediction result](screenshots/03_prediction_result.png)
![Data analysis](screenshots/04_data_analysis.png)
![Model performance](screenshots/05_model_performance.png)
![About the project](screenshots/06_about_project.png)

## Tests

```powershell
pytest -q
```

See [`reports/testing_report.md`](reports/testing_report.md) for the executed test results and any environment-dependent limitations.

## Limitations and future work

This is one year of one-city historical data; temporal patterns, weather, and demand can change. No station-level location, bicycle availability, events, or live weather are available. The chronological holdout is useful for historical evaluation but is not a guarantee of future performance. Future work could add appropriately licensed multi-year and station-level data, live weather, model-drift monitoring, and prediction intervals after independent validation.

## Student

- **Student:** Rashi Mishra
- **College:** GH Raisoni College of Engineering and Management, Nagpur
- **Program:** VOIS Internship Project

## Data and software licensing

The MIT license in this repository applies to project code. The supplied dataset is separate; its original terms, attribution, and redistribution restrictions continue to apply. Verify those terms before redistributing the dataset or publishing it to a public repository.
