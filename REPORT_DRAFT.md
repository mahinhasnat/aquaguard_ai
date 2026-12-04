# AquaGuard AI: An Explainable and Uncertainty-Aware Machine Learning Framework for Short-Term River Water Level Forecasting and Flood Risk Assessment in Bangladesh

Team: ______ | Institution: ______ | Science Fest, 18-19 December 2026
> Replace every **[FILL: file]** with a number from your REAL run. Do not publish demo numbers.

## Abstract
Floods are a recurring hazard in Bangladesh, and short-term water-level forecasts support preparedness. We present AquaGuard AI, a research prototype that forecasts daily river water level at +1 and +2 days for **[FILL: n]** stations using lagged water level, catchment rainfall and seasonal features. Persistence, Random Forest and XGBoost were compared on a held-out, time-ordered test period (**[FILL: years]**). XGBoost reduced MAE from **[FILL: results_1d.csv Persistence MAE]** m to **[FILL: XGBoost MAE]** m at +1 day (skill vs Persistence **[FILL]**) and flood-class recall reached **[FILL]**. An 80% prediction interval from validation residuals achieved **[FILL: coverage]** coverage, and SHAP explains model reliance. A leave-one-station-out test measures generalisation. The system is a research prototype, not a replacement for FFWC warnings.

## 1. Introduction
Bangladesh's low-lying deltaic geography and monsoon rainfall make it highly flood-prone. Official forecasting is provided by FFWC/BWDB. This work explores a lightweight, explainable ML complement for short-term forecasts, emphasising honest baselines, uncertainty and interpretability.

## 2. Literature Review and Research Gap
Operational forecasting combines observed water levels, rainfall and hydrodynamic models. ML studies report good short-lead skill but often omit simple persistence baselines, uncertainty and explanation. **[FILL: add 5-8 cited papers.]** Gap: a reproducible, baseline-controlled, explainable and uncertainty-aware pipeline evaluated per station and on unseen stations.

## 3. Objectives
RQ1-RQ5 and hypotheses H1-H4 as in the implementation guide, chapter 4.

## 4. Dataset
Water level and danger levels: BWDB FFWC. Rainfall: NASA GPM IMERG (or CHIRPS), averaged over each station catchment. Stations: **[FILL: names, IDs, period]**. Missing data: **[FILL %]**; gaps up to 2 days linearly interpolated, longer gaps left missing and rows dropped.

## 5. Methodology
**Features (13):** water level, 1/3-day change, lags (1, 3, 7), 7-day mean, rainfall sums (1, 3, 7 days), month sin/cos, margin to danger level. **Targets:** level at +1 and +2 days. All lags and targets are built per station. **Split:** Train before 2022, Validation 2022, Test from 2023; no random splitting. **Models:** Persistence; Random Forest (300 trees); XGBoost with early stopping on validation. Direct and delta (target minus current level) formulations were compared on validation MAE.

## 6. Experimental Setup
Metrics: MAE, RMSE, NSE, skill vs Persistence (1 - MSE/MSE_persistence), flood recall/precision/F1 (level >= danger level). Risk classes from forecast minus danger level: Normal (< -0.5 m), Watch (-0.5 to 0), Flood (0 to +1.0), Severe (>= +1.0); thresholds **[FILL: justification]**. Interval: 10th/90th percentile of validation residuals. Spatial test: leave-one-station-out.

## 7. Results and Discussion
Insert `results_1d.csv`, `results_2d.csv`, `model_comparison.png`, `forecast_example.png`, `confusion_matrix_1d.png`, station table, spatial table. Discuss: (a) did ML beat Persistence (H1)? (b) effect of rainfall features (H2; run an ablation without rain features); (c) +2d error vs +1d (H3); (d) unseen-station drop (H4). **Failure analysis [FILL]:** dates/stations with the largest errors and likely causes (e.g., upstream rain not captured).

## 8. Explainability and Uncertainty
SHAP indicates which features the model relied on **[FILL]**; this does not establish physical causation. Interval coverage was **[FILL]** versus the 80% target; deviations are discussed honestly.

## 9. Limitations
Few stations; daily resolution; no upstream gauges or weather forecasts; risk class is not a calibrated probability; prototype not validated by authorities.

## 10. Conclusion and Future Work
Hourly data, upstream stations and forecast rainfall, more stations, probability calibration, validation with FFWC.

## References
FFWC/BWDB; Huffman et al., GPM IMERG; Funk et al., CHIRPS; Lundberg and Lee (2017) SHAP; Chen and Guestrin (2016) XGBoost; Nash and Sutcliffe (1970).
