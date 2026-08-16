"""
Merge raw Agile prices (half-hourly) with weather (hourly) into a single
clean, gap-checked modeling table.

Usage:
    python -m src.data.build_dataset
"""

from __future__ import annotations

import pandas as pd

import config


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = pd.read_csv(config.RAW_DATA_DIR / "agile_prices.csv", parse_dates=["timestamp"])
    weather = pd.read_csv(config.RAW_DATA_DIR / "weather.csv", parse_dates=["timestamp"])
    prices["timestamp"] = pd.to_datetime(prices["timestamp"], utc=True)
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True)
    return prices, weather


def report_gaps(df: pd.DataFrame, freq: str, label: str) -> None:
    """Print a quick summary of missing timestamps — Octopus data does have gaps."""
    full_range = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq=freq, tz="UTC")
    missing = full_range.difference(df["timestamp"])
    pct = 100 * len(missing) / len(full_range)
    print(f"[{label}] {len(missing):,} / {len(full_range):,} timestamps missing ({pct:.2f}%)")


def build_dataset() -> pd.DataFrame:
    prices, weather = load_raw()

    report_gaps(prices, freq="30min", label="prices")
    report_gaps(weather, freq="h", label="weather")

    # Weather is hourly; upsample to half-hourly and forward-fill so it aligns
    # with the price series. This is a reasonable approximation — weather
    # doesn't change meaningfully within a 30-minute window.
    weather = weather.set_index("timestamp").sort_index()
    weather_half_hourly = weather.resample("30min").ffill().reset_index()

    df = pd.merge(prices, weather_half_hourly, on="timestamp", how="left")

    # Fill any remaining small weather gaps; drop rows with no price (the target).
    df[config.WEATHER_HOURLY_VARS] = df[config.WEATHER_HOURLY_VARS].ffill().bfill()
    df = df.dropna(subset=["price_p_per_kwh"]).reset_index(drop=True)

    out_path = config.PROCESSED_DATA_DIR / "dataset.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved merged dataset: {len(df):,} rows -> {out_path}")
    return df


if __name__ == "__main__":
    build_dataset()
