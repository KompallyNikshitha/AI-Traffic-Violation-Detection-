@echo off
REM ============================================================
REM  AI Traffic Violation Detector — FULL SETUP & RUN SCRIPT
REM  Run this from your project folder inside the venv:
REM
REM     cd C:\AI_Traffic_Violation_Detector
REM     .\venv\Scripts\activate
REM     run_all.bat
REM ============================================================

echo.
echo ============================================================
echo   AI Traffic Violation Detector — Full Pipeline
echo ============================================================
echo.

REM ── STEP 0: Delete old 2-class model so retrain happens ────
echo [STEP 0] Removing old 2-class model if it exists...
IF EXIST "runs\detect\violation_model\weights\best.pt" (
    del /f /q "runs\detect\violation_model\weights\best.pt"
    echo   Deleted old best.pt
) ELSE (
    echo   No old model found — skipping
)
echo.

REM ── STEP 1: Prepare dataset ─────────────────────────────────
echo [STEP 1] Preparing Kaggle dataset (3-class)...
python prepare_dataset.py
IF ERRORLEVEL 1 (
    echo   ERROR in prepare_dataset.py — stopping.
    pause
    exit /b 1
)
echo.

REM ── STEP 2: Train model ─────────────────────────────────────
echo [STEP 2] Training 3-class YOLOv8 model...
echo   This may take 15-60 minutes depending on your hardware.
python train_model.py
IF ERRORLEVEL 1 (
    echo   ERROR in train_model.py — stopping.
    pause
    exit /b 1
)
echo.

REM ── STEP 3: Generate violations from dataset images ─────────
echo [STEP 3] Generating violations from Kaggle val images...
python generate_violations_json.py
IF ERRORLEVEL 1 (
    echo   ERROR in generate_violations_json.py — stopping.
    pause
    exit /b 1
)
echo.

REM ── STEP 4: Launch dashboard ────────────────────────────────
echo [STEP 4] Launching Streamlit dashboard...
echo   Open browser at: http://localhost:8501
echo   Press Ctrl+C to stop.
echo.
streamlit run dashboard\app.py

pause