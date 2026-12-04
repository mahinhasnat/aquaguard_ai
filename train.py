"""Steps 4-6 - Persistence baseline, Random Forest, XGBoost, risk classes,
80% prediction interval, Leave-One-Station-Out spatial test, SHAP. Time-based split only."""
import json, warnings, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, confusion_matrix
from config import *
warnings.filterwarnings("ignore")
try:
    from xgboost import XGBRegressor; BACKEND = "XGBoost"
except ImportError:
    BACKEND = "HistGradientBoosting (fallback - install xgboost for final run)"
try:
    import shap; HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
print("Boosting backend:", BACKEND, "| SHAP:", HAS_SHAP)

df = pd.read_csv(DATA / "aquaguard_dataset.csv", parse_dates=["date"])
stations = pd.read_csv(DATA / "stations.csv")
train, valid = df[df.date < TRAIN_END], df[(df.date >= TRAIN_END) & (df.date < VALID_END)]
test = df[df.date >= VALID_END].copy().reset_index(drop=True)

def evaluate(y, p, base=None):
    y, p = np.asarray(y), np.asarray(p)
    mse = mean_squared_error(y, p)
    out = {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mse),
           "NSE": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)}
    if base is not None:
        out["Skill_vs_Persistence"] = 1 - mse / mean_squared_error(y, base)
    return out

def to_risk(level, danger):
    d = np.asarray(level) - np.asarray(danger)
    return np.select([d >= SEVERE_M, d >= 0, d >= -WATCH_M], ["Severe", "Flood", "Watch"], default="Normal")

def flood_metrics(y, p, danger):
    t, q = np.asarray(y) >= np.asarray(danger), np.asarray(p) >= np.asarray(danger)
    tp, fp, fn = (t & q).sum(), (~t & q).sum(), (t & ~q).sum()
    rec, pre = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return {"Flood_Recall": rec, "Flood_Precision": pre, "Flood_F1": 2 * rec * pre / max(rec + pre, 1e-9)}

def make_boost(Xtr, ytr, Xva, yva):
    if BACKEND == "XGBoost":
        m = XGBRegressor(n_estimators=800, max_depth=5, learning_rate=0.03, subsample=0.8,
                         colsample_bytree=0.8, early_stopping_rounds=30, random_state=42)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    else:
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=5,
                                          early_stopping=False, random_state=42).fit(Xtr, ytr)
    return m

metrics_all, tables = {"backend": BACKEND, "data_source": stations["data_source"].iloc[0]
                       if "data_source" in stations else "REAL"}, {}
for h in HORIZONS:
    tgt = f"target_{h}d"
    d = lambda part: part[tgt] - part["water_level"]          # delta target
    base_test = test["water_level"].values
    rows = {}
    pers = base_test
    rows["Persistence"] = {**evaluate(test[tgt], pers, pers), **flood_metrics(test[tgt], pers, test.danger_level)}

    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf.fit(train[FEATURES], d(train))
    p_rf = base_test + rf.predict(test[FEATURES])
    rows["RandomForest (delta)"] = {**evaluate(test[tgt], p_rf, pers), **flood_metrics(test[tgt], p_rf, test.danger_level)}

    # boosting: compare direct vs delta, choose by VALIDATION MAE (test is touched once)
    direct = make_boost(train[FEATURES], train[tgt], valid[FEATURES], valid[tgt])
    delta = make_boost(train[FEATURES], d(train), valid[FEATURES], d(valid))
    v_dir = mean_absolute_error(valid[tgt], direct.predict(valid[FEATURES]))
    v_del = mean_absolute_error(valid[tgt], valid["water_level"] + delta.predict(valid[FEATURES]))
    pred_fn = {"direct": lambda m, X: m.predict(X), "delta": lambda m, X: X["water_level"].values + m.predict(X)}
    name = "XGBoost" if BACKEND == "XGBoost" else "GradBoost"
    for mode, m in (("direct", direct), ("delta", delta)):
        p = pred_fn[mode](m, test[FEATURES])
        rows[f"{name} ({mode})"] = {**evaluate(test[tgt], p, pers), **flood_metrics(test[tgt], p, test.danger_level)}
    mode, final = ("delta", delta) if v_del <= v_dir else ("direct", direct)
    print(f"+{h}d final boosting variant: {mode} (valid MAE direct={v_dir:.3f}, delta={v_del:.3f})")

    p_test = pred_fn[mode](final, test[FEATURES])
    res = valid[tgt] - pred_fn[mode](final, valid[FEATURES])          # validation residuals
    lo, hi = np.quantile(res, [0.10, 0.90])
    test[f"pred_{h}d"], test[f"pred_lo_{h}d"], test[f"pred_hi_{h}d"] = p_test, p_test + lo, p_test + hi
    cov = float(((test[tgt] >= test[f"pred_lo_{h}d"]) & (test[tgt] <= test[f"pred_hi_{h}d"])).mean())
    test[f"risk_pred_{h}d"], test[f"risk_true_{h}d"] = to_risk(p_test, test.danger_level), to_risk(test[tgt], test.danger_level)

    tab = pd.DataFrame(rows).T.round(4); tab.to_csv(DATA / f"results_{h}d.csv"); tables[h] = tab
    print(f"\n=== +{h} day (test: {test.date.min().date()} -> {test.date.max().date()}) ===\n{tab}\n80% interval coverage: {cov:.1%}")
    metrics_all[f"{h}d"] = {"final_mode": mode, "coverage_80": cov, "interval_offsets": [float(lo), float(hi)],
                            "n_test": int(len(test)), "n_test_flood_days": int((test[tgt] >= test.danger_level).sum())}

    # per-station performance
    ps = []
    for sid, g in test.groupby("station_id"):
        e = evaluate(g[tgt], g[f"pred_{h}d"], g["water_level"])
        ps.append({"station_id": sid, "horizon": f"+{h}d", **e, **flood_metrics(g[tgt], g[f"pred_{h}d"], g.danger_level)})
    pd.DataFrame(ps).round(4).to_csv(DATA / f"station_performance_{h}d.csv", index=False)

    # spatial test (RQ5): train on other stations, test on the unseen station
    sp = []
    for sid in df.station_id.unique():
        o_tr, o_va = train[train.station_id != sid], valid[valid.station_id != sid]
        t_s = test[test.station_id == sid]
        m = make_boost(o_tr[FEATURES], o_tr[tgt] - o_tr.water_level if mode == "delta" else o_tr[tgt],
                       o_va[FEATURES], o_va[tgt] - o_va.water_level if mode == "delta" else o_va[tgt])
        p = pred_fn[mode](m, t_s[FEATURES])
        sp.append({"held_out_station": sid, "horizon": f"+{h}d",
                   **evaluate(t_s[tgt], p, t_s.water_level), **flood_metrics(t_s[tgt], p, t_s.danger_level)})
    pd.DataFrame(sp).round(4).to_csv(DATA / f"spatial_test_{h}d.csv", index=False)

    joblib.dump({"model": final, "mode": mode, "features": FEATURES, "horizon": h, "backend": BACKEND,
                 "interval_offsets": [float(lo), float(hi)]}, MODELS / f"xgb_{h}d.joblib")

    if h == 1:   # explainability + figures for +1d
        if HAS_SHAP and BACKEND == "XGBoost":
            sv = shap.TreeExplainer(final)(test[FEATURES])
            shap.plots.beeswarm(sv, show=False); plt.savefig(FIGS / "shap_summary.png", dpi=200, bbox_inches="tight"); plt.close()
            shap.plots.waterfall(sv[int(np.argmax(p_test))], show=False)
            plt.savefig(FIGS / "shap_waterfall.png", dpi=200, bbox_inches="tight"); plt.close()
        else:
            pi = permutation_importance(final, test[FEATURES], test[tgt] - test.water_level if mode == "delta" else test[tgt],
                                        n_repeats=5, random_state=42, n_jobs=-1)
            s = pd.Series(pi.importances_mean, FEATURES).sort_values()
            s.plot.barh(figsize=(7, 5), title="Permutation importance (SHAP unavailable here)"); plt.tight_layout()
            plt.savefig(FIGS / "feature_importance.png", dpi=200); plt.close()
        cm = confusion_matrix(test.risk_true_1d, test.risk_pred_1d, labels=["Normal", "Watch", "Flood", "Severe"])
        pd.DataFrame(cm, index=["Normal", "Watch", "Flood", "Severe"], columns=["Normal", "Watch", "Flood", "Severe"]).to_csv(DATA / "confusion_1d.csv")
        fig, ax = plt.subplots(figsize=(5, 4)); ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(["Normal", "Watch", "Flood", "Severe"]); ax.set_yticklabels(["Normal", "Watch", "Flood", "Severe"])
        for i in range(4):
            for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Observed"); ax.set_title("Risk confusion matrix (+1d)")
        plt.tight_layout(); plt.savefig(FIGS / "confusion_matrix_1d.png", dpi=200); plt.close()

# comparison figure
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, h in zip(axs, HORIZONS):
    tables[h]["MAE"].plot.barh(ax=ax, color="#2a7fba"); ax.set_title(f"MAE (m), +{h} day - lower is better")
plt.tight_layout(); plt.savefig(FIGS / "model_comparison.png", dpi=200); plt.close()

# example forecast figure
sid = test.station_id.iloc[0]; g = test[test.station_id == sid].tail(180)
plt.figure(figsize=(10, 4)); plt.plot(g.date, g.target_1d, label="Observed"); plt.plot(g.date, g.pred_1d, label="Forecast +1d")
plt.fill_between(g.date, g.pred_lo_1d, g.pred_hi_1d, alpha=0.25, label="80% interval")
plt.axhline(g.danger_level.iloc[0], ls="--", c="r", label="Danger level"); plt.legend(); plt.title(f"{sid}: test period"); plt.tight_layout()
plt.savefig(FIGS / "forecast_example.png", dpi=200); plt.close()

test.to_csv(DATA / "predictions_test.csv", index=False)
json.dump(metrics_all, open(DATA / "metrics.json", "w"), indent=2)
print("\nSaved: predictions_test.csv, results_*.csv, station_performance_*.csv, spatial_test_*.csv, models/, figures/")
