"""Step 2 - NASA IMERG catchment-mean rainfall (needs free NASA Earthdata account + internet).
Edit CATCHMENTS bounding boxes (west, south, east, north). Fallback: CHIRPS daily."""
import earthaccess, xarray as xr, pandas as pd
from config import DATA

CATCHMENTS = {"C_NE": (90.5, 24.2, 92.5, 25.9)}   # add one entry per station catchment
earthaccess.login()
frames = []
for name, bbox in CATCHMENTS.items():
    res = earthaccess.search_data(short_name="GPM_3IMERGDF", version="07",
                                  temporal=("2015-01-01", "2025-12-31"), bounding_box=bbox)
    files = earthaccess.download(res, str(DATA / f"imerg_{name}"))
    ds = xr.open_mfdataset(files, combine="by_coords")   # check ds.data_vars for the variable name
    r = ds["precipitation"].mean(dim=["lat", "lon"]).to_dataframe().reset_index()
    r = r.rename(columns={"time": "date", "precipitation": "rain_mm"})
    r["date"] = pd.to_datetime(r["date"].astype(str).str[:10]); r["catchment"] = name
    frames.append(r[["catchment", "date", "rain_mm"]])
pd.concat(frames).to_csv(DATA / "rain_catchment.csv", index=False)
