"""Creates a SYNTHETIC demo dataset so the whole pipeline and dashboard can run
before real FFWC/IMERG data is collected. NOT real data - never present it as such.
Replace with real data (collect_ffwc.py / collect_rain.py) for the final submission."""
import numpy as np, pandas as pd
from config import DATA

STATIONS = [  # placeholder IDs/values, NOT official FFWC identifiers
    ("DEMO_NE", "Demo NE Station", "Surma-Kushiyara (demo)", "North-East", "C_NE", 24.90, 91.87, 11),
    ("DEMO_N",  "Demo North Station", "Brahmaputra-Jamuna (demo)", "North", "C_N", 25.40, 89.70, 22),
    ("DEMO_NW", "Demo North-West Station", "Teesta (demo)", "North-West", "C_NW", 25.80, 89.00, 33),
    ("DEMO_C",  "Demo Central Station", "Ganges-Padma (demo)", "Central", "C_C", 23.90, 89.40, 44),
]
dates = pd.date_range("2015-01-01", "2025-12-31", freq="D")
m = dates.month.values
monsoon = (m >= 6) & (m <= 9)
wl_rows, rain_rows, st_rows = [], [], []

for sid, name, river, region, cat, lat, lon, seed in STATIONS:
    rng = np.random.default_rng(seed)
    p_wet = np.where(monsoon, 0.75, np.where((m == 5) | (m == 10), 0.35, 0.08))
    rain = rng.binomial(1, p_wet) * rng.gamma(0.9, np.where(monsoon, 16, 6))
    rain += (rng.random(len(dates)) < np.where(monsoon, 0.02, 0.002)) * rng.gamma(4, 25)
    lag, k, gain = rng.integers(2, 5), rng.uniform(0.93, 0.97), rng.uniform(0.30, 0.40)
    kern = np.exp(-0.5 * ((np.arange(8) - lag) / 1.2) ** 2); kern /= kern.sum()
    u = np.convolve(rain, kern)[: len(rain)]
    S, store = 0.0, np.empty(len(u))
    for i, ui in enumerate(u):
        S = k * S + ui; store[i] = S
    noise = np.zeros(len(u))
    for i in range(1, len(u)):
        noise[i] = 0.8 * noise[i - 1] + rng.normal(0, 0.04)
    level = 2.0 + rng.uniform(0, 3) + gain * np.sqrt(store) + 0.5 * np.sin(2 * np.pi * (dates.dayofyear.values - 120) / 365) + noise
    danger = round(float(np.quantile(level, 0.97)), 2)
    df = pd.DataFrame({"station_id": sid, "date": dates, "water_level": level.round(3),
                       "danger_level": danger, "lat": lat, "lon": lon})
    keep = rng.random(len(df)) > 0.03                    # ~3% random missing days
    keep[900:910] = False                                # one 10-day gap
    wl_rows.append(df[keep])
    rain_rows.append(pd.DataFrame({"catchment": cat, "date": dates, "rain_mm": rain.round(2)}))
    st_rows.append(dict(station_id=sid, name=name, river=river, region=region, catchment=cat,
                        lat=lat, lon=lon, danger_level=danger, data_source="SYNTHETIC_DEMO"))
    ex = df[df.water_level > danger].groupby(df.date.dt.year).size()
    print(sid, "danger", danger, "flood-days/yr:", ex.to_dict())

pd.concat(wl_rows).to_csv(DATA / "waterlevel_all_stations.csv", index=False)
pd.concat(rain_rows).to_csv(DATA / "rain_catchment.csv", index=False)
pd.DataFrame(st_rows).to_csv(DATA / "stations.csv", index=False)
print("Synthetic demo data written to", DATA)
