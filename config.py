"""AquaGuard AI - shared configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, FIGS = ROOT / "data", ROOT / "models", ROOT / "figures"
for _p in (DATA, MODELS, FIGS):
    _p.mkdir(exist_ok=True)

FEATURES = ["water_level", "wl_change_1d", "wl_change_3d", "wl_lag_1", "wl_lag_3",
            "wl_lag_7", "wl_roll_mean_7d", "rain_1d", "rain_3d", "rain_7d",
            "month_sin", "month_cos", "margin_to_danger"]
HORIZONS = (1, 2)                 # +1 day, +2 day (daily data)
TRAIN_END, VALID_END = "2022-01-01", "2023-01-01"   # Train <2022 | Valid 2022 | Test >=2023
WATCH_M, SEVERE_M = 0.5, 1.0      # risk thresholds (metres) - justify in report
