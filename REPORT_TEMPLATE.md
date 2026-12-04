# AquaGuard AI: An Explainable and Uncertainty-Aware Machine Learning Framework for Short-Term River Water Level Forecasting and Flood Risk Assessment in Bangladesh

**Team:** … | **School/College:** … | **Science Fest, 18–19 Dec 2026**

## Abstract (150–200 words)
Problem · method · key numbers from `data/results_1d.csv` (vs Persistence) · limitation.

## 1. Introduction & Problem Statement
Flood impact in Bangladesh; why short-term forecasting matters.

## 2. Literature Review & Research Gap
FFWC current approach (water level, rainfall, hydrodynamic models); ML studies; our difference.

## 3. Objectives
RQ1–RQ5 and H1–H4 (see implementation guide ch. 4).

## 4. Dataset
Sources (FFWC, NASA IMERG/CHIRPS), period, stations, missing %, cleaning (interpolate ≤2 days). Paste `--check` output.

## 5. Methodology
Features (13), targets (+1d, +2d), time split (Train <2022, Valid 2022, Test ≥2023), models, delta-vs-direct target.

## 6. Experimental Setup
Hyperparameters, metrics (MAE, RMSE, NSE, Skill vs Persistence, Flood Recall/Precision/F1), risk thresholds (−0.5/+1.0 m, justify).

## 7. Results & Discussion
Tables: `results_1d.csv`, `results_2d.csv`. Figures: `model_comparison.png`, `forecast_example.png`, `confusion_matrix_1d.png`.
Per-station (`station_performance_*.csv`) · Spatial test (`spatial_test_*.csv`) · **Where the model fails** (be specific).

## 8. Explainability & Uncertainty
SHAP summary/waterfall ("model relied on…", not "caused"). Interval coverage vs 80% target.

## 9. Limitations
Few stations, daily resolution, no upstream data, risk score not calibrated probability, prototype only.

## 10. Conclusion & Future Work
Hourly data, upstream stations, more stations, calibration, authority validation.

## References
FFWC/BWDB · NASA GPM IMERG · CHIRPS · Copernicus DEM · SHAP (Lundberg & Lee, 2017) · XGBoost (Chen & Guestrin, 2016)
