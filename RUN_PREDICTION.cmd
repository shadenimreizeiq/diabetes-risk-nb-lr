@echo off
setlocal
cd /d "%~dp0"
title Diabetes Project - Saved Model Prediction
if not exist ".review-venv\Scripts\python.exe" (
    echo First run: setting up the pinned environment. Python 3.13.14 is required.
    python review.py setup
    if errorlevel 1 goto finish
)
echo Input example:
type example_input.json
echo.
".review-venv\Scripts\python.exe" review.py predict
:finish
echo.
echo See HOW_TO_RUN_AR.md or REVIEWER_GUIDE.md for instructions.
pause
