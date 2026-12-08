# Testing report

## Automated tests

Executed from the project directory:

```text
pytest -q
11 passed
```

The suite checks day-first date parsing, the actual dataset dimensions and complete daily hour coverage, duplicate observations, categorical validation, numeric validation, missing-feature imputation inside the model pipeline, shared target-free feature generation, chronological split ordering and counts, time-series model training, categorical one-hot handling, input validation, non-negative integer predictions, zero rentals on non-functioning days, and model serialization and reload.

## End-to-end checks

- Executed every cell in `notebooks/Seoul_Bike_Sharing_Demand_Analysis.ipynb` with Jupyter `nbconvert --execute`; execution completed successfully and saved the resulting notebook outputs and figures.
- Trained and evaluated all six requested regression estimators using the chronological training/test split and three expanding-window validation folds. The model was selected using training-validation MAE, then evaluated on the untouched test period.
- Started the Streamlit app and confirmed its health endpoint returned HTTP 200. Opened the Home, Demand prediction, Data analysis, Model performance, and About project pages in a browser. Generated a functioning-day prediction (645 bikes for the displayed sample input) and confirmed selecting a non-functioning day returns **0 bikes** with the domain-rule explanation.
- Captured six genuine screenshots from the running local app under `screenshots/`.
- Opened the generated PPTX in Microsoft PowerPoint automation and verified it contains seven slides with the original slide dimensions and no template instruction placeholders. Exported the PDF with PowerPoint and verified its seven-page PDF page tree.
- Ran `python -m pip check`; no broken requirements were reported.

The workspace already had a listener on port 8501, which was left untouched. Browser verification and screenshots used this project’s local Streamlit process on port 8502 instead.

## Failures found and fixes applied

- Made the data normalizer accept both source headers and already-standardized column names, and made text dates parse consistently as day-first during feature generation.
- Fixed the analysis-page date filter to compare timestamps rather than Python `date` values with Pandas datetimes.
- Replaced unsupported Streamlit navigation icons and added an explicit Home dashboard page.
- Added file-modification-aware model metadata and model caching so refreshed artifacts can load without stale dashboard reports.
- Added training-only feature imputation for missing predictors while rejecting missing targets, dates, and hours; invalid numeric values now raise validation errors.

The final automated test run passed all 11 tests. No known failing tests remain.

## Remaining limitations

- The dataset covers one city and one year; future operating conditions can differ from the historical holdout.
- The project has not been published to GitHub or deployed publicly. GitHub CLI/authenticated repository-creation capability was not available in the environment.
- Port 8501 was occupied during verification; it was not stopped or modified. If it is still occupied when launching the app, use the actual local port printed by Streamlit.
