"""
data.py - Load, clean and split the REAL household demand data.

Dataset: UCI "Individual Household Electric Power Consumption"
(one house in Sceaux, France, Dec-2006 .. Nov-2010, 1-minute resolution).

Pipeline
  1. Read the raw minute-level file ('?' marks missing readings).
  2. Resample Global_active_power (kW) to HOURLY means.
     Mean kW over one hour == kWh consumed in that hour, so one RL step = one hour.
  3. Fill short gaps (<= 3 h) by linear interpolation; longer outages are left
     as NaN and any day touching them is dropped (we never invent whole days).
  4. Cut the series into daily episodes of 24 hourly values, plus the demand of
     the hour just before midnight (the agent observes the *previous* hour).
  5. Split chronologically by year so no future data leaks into training:
        train = 2007, validation = 2008 (tuning), test = 2009 and 2010 (generalisation).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "household_power_consumption.txt"
CACHE_FILE = ROOT / "data" / "hourly_kw.csv"

# Chronological splits (inclusive date ranges).
SPLITS = {
    "train": ("2007-01-01", "2007-12-31"),
    "val": ("2008-01-01", "2008-12-31"),
    "test_2009": ("2009-01-01", "2009-12-31"),
    "test_2010": ("2010-01-01", "2010-12-31"),
}


def load_hourly() -> pd.Series:
    """Return the cleaned hourly demand series in kW (cached after first run)."""
    if CACHE_FILE.exists():
        return pd.read_csv(CACHE_FILE, index_col=0, parse_dates=True)["kw"]
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"{RAW_FILE} not found. Run `python -m energy_rl.download` first."
        )
    raw = pd.read_csv(
        RAW_FILE, sep=";", na_values="?", low_memory=False,
        usecols=["Date", "Time", "Global_active_power"],
    )
    idx = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    minute = pd.Series(raw["Global_active_power"].to_numpy(dtype=float), index=idx)
    # A hour with <30 valid minutes is treated as missing rather than trusting a tiny sample.
    counts = minute.resample("h").count()
    hourly = minute.resample("h").mean().where(counts >= 30)
    hourly = hourly.interpolate(limit=3, limit_area="inside")
    hourly.rename("kw").to_frame().to_csv(CACHE_FILE)
    return hourly.rename("kw")


def daily_episodes(hourly: pd.Series, start: str, end: str):
    """
    Build episodes for [start, end].

    Returns
      days  : float array (n_days, 25). Column 0 = demand of 23:00 on the previous
              day (what the agent sees at midnight); columns 1..24 = the 24 hours.
      dates : list of the episode dates.
    Days with any missing hour are dropped.
    """
    days, dates = [], []
    for day in pd.date_range(start, end, freq="D"):
        window = hourly.reindex(pd.date_range(day - pd.Timedelta(hours=1), periods=25, freq="h"))
        if window.isna().any():
            continue
        days.append(window.to_numpy())
        dates.append(day.date())
    return np.asarray(days), dates


def load_splits():
    """Dict split_name -> (days, dates) for every split in SPLITS."""
    hourly = load_hourly()
    return {name: daily_episodes(hourly, *rng) for name, rng in SPLITS.items()}


if __name__ == "__main__":
    # Quick data report: run `python -m energy_rl.data`
    h = load_hourly()
    print(f"hourly points: {len(h)}, missing after cleaning: {h.isna().sum()}")
    print(h.describe().round(3))
    for name, (d, dates) in load_splits().items():
        print(f"{name:10s} days={len(d):4d}  mean={d[:, 1:].mean():.3f} kW  "
              f"p90={np.percentile(d[:, 1:], 90):.3f} kW  max={d[:, 1:].max():.3f} kW")
