"""
Feature engineering for the price-forecasting model.

Design notes:
- All lag/rolling features are computed strictly from the past — no feature
  is allowed to see the target at or after its own timestamp (no leakage).
- Time-of-day and day-of-week are cyclically encoded (sin/cos) rather than
  left as raw integers, so the model sees "23:30 is close to 00:00".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

SLOTS_PER_DAY = config.SLOTS_PER_DAY  # 48


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df["timestamp"]

    slot_of_day = ts.dt.hour * 2 + (ts.dt.minute // 30)  # 0..47
    df["slot_sin"] = np.sin(2 * np.pi * slot_of_day / SLOTS_PER_DAY)
    df["slot_cos"] = np.cos(2 * np.pi * slot_of_day / SLOTS_PER_DAY)

    dow = ts.dt.dayofweek  # 0=Mon
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    df["is_weekend"] = (dow >= 5).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, target_col: str = "price_p_per_kwh") -> pd.DataFrame:
    df = df.copy()
    # Same slot, previous day / previous week — the strongest naive predictors
    # for a periodic series like this.
    df["lag_1day"] = df[target_col].shift(SLOTS_PER_DAY)
    df["lag_2day"] = df[target_col].shift(SLOTS_PER_DAY * 2)
    df["lag_1week"] = df[target_col].shift(SLOTS_PER_DAY * 7)

    # Rolling stats over the trailing day and trailing week, shifted by one
    # slot so the current slot's own price never leaks into its features.
    shifted = df[target_col].shift(1)
    df["roll_mean_1day"] = shifted.rolling(SLOTS_PER_DAY).mean()
    df["roll_std_1day"] = shifted.rolling(SLOTS_PER_DAY).std()
    df["roll_mean_1week"] = shifted.rolling(SLOTS_PER_DAY * 7).mean()
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in config.WEATHER_HOURLY_VARS:
        if col in df.columns:
            df[f"{col}_lag_1day"] = df[col].shift(SLOTS_PER_DAY)
    return df


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: calendar + lag + weather features, then drop warm-up rows
    that don't have enough history for the longest lag (1 week)."""
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_weather_features(df)
    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLUMNS = [
    "slot_sin", "slot_cos", "dow_sin", "dow_cos", "is_weekend",
    "lag_1day", "lag_2day", "lag_1week",
    "roll_mean_1day", "roll_std_1day", "roll_mean_1week",
    "temperature_2m_lag_1day", "wind_speed_10m_lag_1day", "cloud_cover_lag_1day",
]
TARGET_COLUMN = "price_p_per_kwh"


if __name__ == "__main__":
    raw = pd.read_parquet(config.PROCESSED_DATA_DIR / "dataset.parquet")
    features = build_feature_table(raw)
    out_path = config.PROCESSED_DATA_DIR / "features.parquet"
    features.to_parquet(out_path, index=False)
    print(f"Built feature table: {features.shape} -> {out_path}")
