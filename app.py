"""AquaGuard AI - Streamlit dashboard (reads everything from files; works offline)."""
import json, pandas as pd, plotly.graph_objects as go, streamlit as st
from pathlib import Path

R = Path(__file__).parent
D = R / "data" if (R / "data").exists() else R
F = R / "figures" if (R / "figures").exists() else R
RISK_COL = {"Normal": "#2e9e4f", "Watch": "#e6c200", "Flood": "#f08a00", "Severe": "#d62828"}

st.set_page_config(page_title="AquaGuard AI", layout="wide", page_icon="🌊")
st.title("🌊 AquaGuard AI — Flood Intelligence (Research Prototype)")
st.caption("Not a replacement for official FFWC warnings. Research & educational demonstration only.")

pred = pd.read_csv(D / "predictions_test.csv", parse_dates=["date"])
stn = pd.read_csv(D / "stations.csv")
meta = json.load(open(D / "metrics.json"))
if meta.get("data_source") == "SYNTHETIC_DEMO":
    st.warning("⚠️ DEMO MODE: this dashboard is running on SYNTHETIC data. Replace with real FFWC/IMERG data before presenting results.")

latest = pred.sort_values("date").groupby("station_id").tail(1).merge(stn[["station_id", "name", "river"]], on="station_id")
sid = st.sidebar.selectbox("Station", sorted(pred.station_id.unique()))
st.sidebar.caption(f"Backend: {meta['backend']}")
t1, t2, t3, t4, t5, t6 = st.tabs(["1 Flood Map", "2 AI Prediction", "3 Rainfall Analytics",
                                  "4 Early Warning (Demo)", "5 Explainable AI", "6 Research & Performance"])

with t1:
    fig = go.Figure(go.Scatter(x=latest.lon, y=latest.lat, mode="markers+text", text=latest.station_id,
                               textposition="top center",
                               marker=dict(size=26, color=[RISK_COL[r] for r in latest.risk_pred_1d]),
                               hovertext=latest.apply(lambda r: f"{r['name']}<br>+1d risk: {r.risk_pred_1d}", axis=1)))
    fig.update_layout(xaxis_title="Longitude", yaxis_title="Latitude", height=480, title="Station risk (+1 day forecast)")
    st.plotly_chart(fig, use_container_width=True)
    perf = pd.concat([pd.read_csv(D / f"station_performance_{h}d.csv") for h in (1, 2)])
    st.subheader("Station-wise model performance (test period)")
    st.dataframe(perf, use_container_width=True)

with t2:
    d = pred[pred.station_id == sid].sort_values("date").tail(90); last = d.iloc[-1]
    c = st.columns(5)
    c[0].metric("Water level (m)", f"{last.water_level:.2f}")
    c[1].metric("+1d forecast (m)", f"{last.pred_1d:.2f}", f"{last.pred_1d - last.water_level:+.2f}")
    c[2].metric("+2d forecast (m)", f"{last.pred_2d:.2f}", f"{last.pred_2d - last.water_level:+.2f}")
    c[3].metric("Risk +1d", last.risk_pred_1d); c[4].metric("Risk +2d", last.risk_pred_2d)
    st.info(f"+1d 80% interval: {last.pred_lo_1d:.2f} – {last.pred_hi_1d:.2f} m | "
            f"+2d: {last.pred_lo_2d:.2f} – {last.pred_hi_2d:.2f} m. "
            "Risk label is a model risk class from forecast vs danger level — NOT a flood probability.")
    h = st.radio("Horizon", [1, 2], horizontal=True)
    fig = go.Figure()
    fig.add_scatter(x=d.date, y=d.water_level, name="Observed (today)")
    fig.add_scatter(x=d.date, y=d[f"pred_{h}d"], name=f"Forecast +{h}d")
    fig.add_scatter(x=d.date, y=d[f"pred_hi_{h}d"], line=dict(width=0), showlegend=False)
    fig.add_scatter(x=d.date, y=d[f"pred_lo_{h}d"], fill="tonexty", line=dict(width=0), name="80% interval")
    fig.add_hline(y=last.danger_level, line_dash="dash", line_color="red", annotation_text="Danger level")
    st.plotly_chart(fig, use_container_width=True)

with t3:
    d = pred[pred.station_id == sid].sort_values("date")
    st.plotly_chart(go.Figure(go.Bar(x=d.date, y=d.rain_1d, name="Daily rain (mm)")).update_layout(title="Catchment rainfall (daily)"), use_container_width=True)
    w = d.set_index("date")["rain_1d"].resample("W").sum().reset_index()
    st.plotly_chart(go.Figure(go.Scatter(x=w.date, y=w.rain_1d)).update_layout(title="Weekly total (mm)"), use_container_width=True)
    mm = d.assign(m=d.date.dt.month).groupby("m")["rain_1d"].mean()
    st.plotly_chart(go.Figure(go.Bar(x=mm.index, y=mm.values)).update_layout(title="Mean daily rainfall by month (historical comparison)"), use_container_width=True)

with t4:
    st.error("PROTOTYPE / DEMO — no SMS or official alert is sent. Cards are illustrative only.")
    for _, r in latest.iterrows():
        worst = max([r.risk_pred_1d, r.risk_pred_2d], key=list(RISK_COL).index)
        (st.success if worst == "Normal" else st.warning if worst in ("Watch", "Flood") else st.error)(
            f"**{r['name']}** ({r.station_id}) — +1d: {r.risk_pred_1d} | +2d: {r.risk_pred_2d} | "
            f"+1d forecast {r.pred_1d:.2f} m vs danger {r.danger_level:.2f} m")

with t5:
    st.write("SHAP shows what the model relied on — it does **not** prove physical causes.")
    for f in ("shap_summary.png", "shap_waterfall.png", "feature_importance.png"):
        if (F / f).exists(): st.image(str(F / f), caption=f)

with t6:
    for h in (1, 2):
        st.subheader(f"Model comparison, +{h} day (test set)")
        st.dataframe(pd.read_csv(D / f"results_{h}d.csv", index_col=0), use_container_width=True)
        st.caption(f"80% interval coverage: {meta[f'{h}d']['coverage_80']:.1%} | final variant: {meta[f'{h}d']['final_mode']}")
        st.subheader(f"Spatial (leave-one-station-out), +{h} day")
        st.dataframe(pd.read_csv(D / f"spatial_test_{h}d.csv"), use_container_width=True)
    st.subheader("Risk confusion matrix (+1d)"); st.dataframe(pd.read_csv(D / "confusion_1d.csv", index_col=0))
    for f in ("model_comparison.png", "forecast_example.png"):
        if (F / f).exists(): st.image(str(F / f))
    st.caption(f"Backend: {meta['backend']} | Data source: {meta['data_source']} | Test rows: {meta['1d']['n_test']}, flood days: {meta['1d']['n_test_flood_days']}")
