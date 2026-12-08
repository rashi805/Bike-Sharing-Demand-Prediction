@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_CMD="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_CMD=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PYTHON_CMD=venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
    echo Python was not found. Install Python 3.10 or newer and try again.
    pause
    exit /b 1
)

"%PYTHON_CMD%" -c "import streamlit, pandas, sklearn, plotly" >nul 2>nul
if errorlevel 1 (
    echo Required packages are missing.
    echo Install them with: "%PYTHON_CMD%" -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "artifacts\best_model.joblib" (
    echo No trained model is available. Training the six regression models now...
    "%PYTHON_CMD%" -m src.model_training
    if errorlevel 1 (
        echo Model training failed. Review the error above.
        pause
        exit /b 1
    )
)

echo Opening Bike Sharing Demand Prediction at http://localhost:8501
"%PYTHON_CMD%" -m streamlit run app/streamlit_app.py
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" echo Streamlit exited with code %APP_EXIT%.
pause
exit /b %APP_EXIT%
