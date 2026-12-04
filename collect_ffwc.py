"""Step 2 - FFWC water level collection (TEMPLATE) + Day-1 Gate checker.
1) Open https://api.ffwc.gov.bd in a browser, find the real endpoints.
2) Fill the <...> parts in fetch_station(), or build the CSV manually from FFWC bulletins.
3) Required CSV (data/waterlevel_all_stations.csv): station_id,date,water_level,danger_level,lat,lon
Run `python src/collect_ffwc.py --check` to apply the Day-1 Gate."""
import sys, requests, pandas as pd
from config import DATA

BASE = "https://api.ffwc.gov.bd"

def fetch_json(path, params=None):
    r = requests.get(f"{BASE}/{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()

def fetch_station(station_id):
    """Fill with the real endpoint, then return a DataFrame with the required columns."""
    raise NotImplementedError("Fill <water-level-endpoint> after inspecting the real API.")
    # wl = pd.DataFrame(fetch_json("<water-level-endpoint>", {"format": "json", "station_id": station_id}))
    # return wl.rename(columns={...})[["station_id","date","water_level","danger_level","lat","lon"]]

def gate_check(path=DATA / "waterlevel_all_stations.csv", min_years=5):
    df = pd.read_csv(path, parse_dates=["date"])
    need = {"station_id", "date", "water_level", "danger_level", "lat", "lon"}
    assert need <= set(df.columns), f"Missing columns: {need - set(df.columns)}"
    print(f"Date range {df.date.min().date()} -> {df.date.max().date()}")
    for sid, g in df.groupby("station_id"):
        span = (g.date.max() - g.date.min()).days
        yrs, miss = span / 365.25, 1 - len(g) / (span + 1)
        fl = int((g.water_level > g.danger_level).sum())
        ok = yrs >= min_years and miss < 0.15 and fl > 0
        print(f"{sid:12s} years={yrs:5.1f} missing={miss:5.1%} flood_days={fl:4d}  {'PASS' if ok else 'FAIL'}")

if __name__ == "__main__":
    gate_check() if "--check" in sys.argv else print(__doc__)
