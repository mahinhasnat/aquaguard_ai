# Poster layout (A1/A0)
Title: AquaGuard AI | Tagline: Know the River Before It Rises
1 Problem -> 2 Data (FFWC + IMERG, stations, period) -> 3 Method (pipeline diagram) -> 4 Results (ONE table: Persistence vs RF vs XGBoost; ONE graph: forecast + 80% band) -> 5 SHAP summary -> 6 Dashboard screenshot -> 7 Limitations + Future work. Add QR code to GitHub.

# 5-minute pitch
0:00-1:00 Problem: floods, why 1-2 day forecasts matter.
1:00-3:00 Method + results: daily data, 13 features, time split, beat Persistence by [X]%, flood recall [Y].
3:00-4:00 Live demo: pick station -> forecast + 80% band -> risk -> SHAP.
4:00-5:00 Limitations + future: prototype, few stations, no upstream data.
Three innovations: Explainable prediction - Uncertainty-aware forecast - Location-based performance intelligence.

# Q&A (answer in your own words)
- Why not just FFWC? We complement it; we add explainability, uncertainty and per-station validation.
- How do you know it's good? Time-based test vs Persistence; spatial test.
- Is 82% risk a probability? No, a model risk score; calibration is future work.
- Data leakage? No random split, per-station lags, past->future only.
- Does SHAP prove cause? No, it shows model reliance.
- Where did it fail? [Fill from your error analysis.]
- Can it send alerts? No, demo cards only.
