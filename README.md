# AquaGuard AI — Explainable & Uncertainty-Aware Flood Forecasting (Research Prototype)

Daily river water-level forecasting (+1 / +2 day) and flood-risk classes for selected Bangladesh stations.
Persistence baseline → Random Forest → XGBoost, 80% prediction interval, SHAP, Streamlit dashboard.
-----
# Final Dashboard
aquaguardai-nric.streamlit.app
-----
## ⚠️ Read first — data status
This folder ships with **SYNTHETIC DEMO DATA** (`src/generate_demo_data.py`) so the full pipeline runs end-to-end.
Station IDs, danger levels and every result in `data/` and `figures/` are **demo values, not real**.
Results were also produced with a *fallback* booster (no XGBoost/SHAP in the build sandbox).
**Before the fair:** collect real data, then re-run the pipeline on your own machine (below).

## Run (VS Code / Colab)
```bash
pip install -r requirements.txt
cd src
python generate_demo_data.py     # DEMO ONLY - skip when you have real data
python features.py               # clean, merge, features, targets
python train.py                  # models, metrics, intervals, spatial test, SHAP, figures
cd .. && streamlit run app.py    # dashboard (works offline)
```

## Switch to REAL data (Days 1-2, Gate 1)
1. Inspect `https://api.ffwc.gov.bd`, fill `src/collect_ffwc.py` (or build CSV from FFWC bulletins).
   Needed: `data/waterlevel_all_stations.csv` (station_id,date,water_level,danger_level,lat,lon).
2. `python src/collect_ffwc.py --check` → needs PASS (5+ years, <15% missing, flood days > 0).
3. `python src/collect_rain.py` (NASA Earthdata login; fallback CHIRPS) → `data/rain_catchment.csv`.
4. Write `data/stations.csv` (station_id,name,river,region,catchment,lat,lon,danger_level,data_source=FFWC+IMERG).
5. Check split years in `src/config.py` (Test must include monsoon/flood days), then run features → train → app.

## Structure
`data/` datasets, predictions, result tables · `models/` xgb_1d/2d.joblib · `figures/` plots ·
`src/` pipeline scripts (replace notebooks; paste into Colab cells if you prefer) · `report/` report template · `app.py` dashboard.

## Rules to remember (Anyone will ask)
No random split · lags/targets per station · risk score ≠ probability · SHAP ≠ causation ·
"Early Warning" is demo only · report Persistence comparison and failures honestly.
