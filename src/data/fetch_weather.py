"""
Pull historical hourly weather (temperature, wind speed, cloud cover) from
Open-Meteo's free archive API. No API key required.

Wind speed and cloud cover are useful features because they proxy for
renewable generation (wind/solar), which is a major driver of UK wholesale
electricity prices.

Usage:
    python -m src.data.fetch_weather --months 12
"""

from __future__ import annotations

import argparse
import datetime as dt

import pandas as pd
import requests

import config


def fetch_historical_weather(
    start_date: dt.date,
    end_date: dt.date,
    lat: float,
    lon: float,
) -> pd.DataFrame:
    """Fetch hourly weather between two dates (inclusive) for a lat/lon point."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(config.WEATHER_HOURLY_VARS),
        "timezone": "UTC",
    }
    resp = requests.get(config.OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()["hourly"]

    df = pd.DataFrame(payload)
    df["timestamp"] = pd.to_datetime(df["time"], utc=True)
    df = df.drop(columns=["time"])
    return df.sort_values("timestamp").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Fetch historical weather matching the Agile price window.")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--region", type=str, default=None, help="Region letter to look up lat/lon for.")
    args = parser.parse_args()

    region = args.region or config.OCTOPUS_REGION
    lat, lon = config.REGION_COORDS.get(region, config.REGION_COORDS["C"])

    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=30 * args.months)

    print(f"Fetching weather from {start_date} to {end_date} at ({lat}, {lon})...")
    df = fetch_historical_weather(start_date, end_date, lat, lon)

    out_path = config.RAW_DATA_DIR / "weather.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} hourly weather records to {out_path}")


if __name__ == "__main__":
    main()
