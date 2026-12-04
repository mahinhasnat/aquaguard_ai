"""Step 3 - clean, merge, feature engineering. All lags/targets are per station (no leakage)."""
import numpy as np, pandas as pd
from config import DATA, FEATURES

wl = pd.read_csv(DATA / "waterlevel_all_stations.csv", parse_dates=["date"])
rain = pd.read_csv(DATA / "rain_catchment.csv", parse_dates=["date"])
st = pd.read_csv(DATA / "stations.csv")[["station_id", "catchment"]]

wl = wl.drop_duplicates(["station_id", "date"]).sort_values(["station_id", "date"])
parts = []
for sid, g in wl.groupby("station_id"):
    meta = g[["danger_level", "lat", "lon"]].iloc[0]
    g = g.set_index("date").asfreq("D")                       # complete the calendar
    g["station_id"] = sid
    for c in meta.index: g[c] = meta[c]
    g["water_level"] = g["water_level"].interpolate(limit=2)  # only gaps <= 2 days
    parts.append(g.reset_index())
df = pd.concat(parts).merge(st, on="station_id", how="left")
df = df.merge(rain, on=["catchment", "date"], how="left").sort_values(["station_id", "date"])

gw = df.groupby("station_id")["water_level"]
df["wl_change_1d"], df["wl_change_3d"] = gw.diff(1), gw.diff(3)
for k in (1, 3, 7):
    df[f"wl_lag_{k}"] = gw.shift(k)
    df[f"rain_{k}d"] = df.groupby("station_id")["rain_mm"].transform(lambda s: s.rolling(k).sum())
df["wl_roll_mean_7d"] = gw.transform(lambda s: s.rolling(7).mean())
df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
df["margin_to_danger"] = df["danger_level"] - df["water_level"]
df["target_1d"], df["target_2d"] = gw.shift(-1), gw.shift(-2)

df = df.dropna(subset=FEATURES + ["target_1d", "target_2d"]).reset_index(drop=True)
df.to_csv(DATA / "aquaguard_dataset.csv", index=False)
print(df.shape, df["station_id"].nunique(), "stations |", df.date.min().date(), "->", df.date.max().date())
