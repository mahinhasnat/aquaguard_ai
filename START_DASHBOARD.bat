@echo off
cd /d "%~dp0"
echo Installing packages (first time only, needs internet)...
python -m pip install -r requirements.txt
echo Starting AquaGuard AI dashboard...
python -m streamlit run app.py
pause
