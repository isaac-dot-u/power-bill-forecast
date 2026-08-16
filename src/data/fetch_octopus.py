"""
Pull historical half-hourly Octopus Agile unit rates from the public,
unauthenticated Octopus Energy REST API.

No API key is needed for product/tariff-rate endpoints.

Usage:
    python -m src.data.fetch_octopus --months 12
"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import Optional

import pandas as pd
import requests

import config


def _find_current_agile_product_code() -> str:
    """The Agile product code changes periodically (e.g. AGILE-24-04-03).
    Look up whichever Agile product is currently live rather than hardcoding it.
    """
    resp = requests.get(config.OCTOPUS_PRODUCTS_URL, params={"is_variable": "true"}, timeout=30)
    resp.raise_for_status()
    products = resp.json()["results"]
    agile_products = [p for p in products if p["code"].startswith("AGILE") and p.get("brand") == "OCTOPUS_ENERGY"]
    if not agile_products:
        raise RuntimeError("No live Agile product found — check the Octopus products endpoint manually.")
    # available_from descending -> most recent product first
    agile_products.sort(key=lambda p: p["available_from"], reverse=True)
    return agile_products[0]["code"]


def _tariff_code(product_code: str, region: str) -> str:
    return f"E-1R-{product_code}-{region}"


def fetch_agile_rates(
    period_from: dt.datetime,
    period_to: dt.datetime,
    region: Optional[str] = None,
    product_code: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch half-hourly Agile unit rates between two datetimes (UTC).

    Returns a DataFrame with columns: [timestamp, price_p_per_kwh].
    """
    region = region or config.OCTOPUS_REGION
    product_code = product_code or _find_current_agile_product_code()
    tariff_code = _tariff_code(product_code, region)

    url = f"{config.OCTOPUS_BASE_URL}/products/{product_code}/electricity-tariffs/{tariff_code}/standard-unit-rates/"

    all_results = []
    params = {
        "period_from": period_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period_to": period_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "page_size": 1500,
    }
    next_url, next_params = url, params
    while next_url:
        resp = requests.get(next_url, params=next_params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        all_results.extend(payload["results"])
        next_url = payload.get("next")
        next_params = None  # `next` already contains the full querystring

    if not all_results:
        raise RuntimeError(
            "No results returned. This usually means the product/region combination "
            "is wrong, or the date range predates that product's availability. "
            f"Tried product_code={product_code}, region={region}."
        )

    df = pd.DataFrame(all_results)
    df["timestamp"] = pd.to_datetime(df["valid_from"], utc=True)
    df = df.rename(columns={"value_inc_vat": "price_p_per_kwh"})
    df = df[["timestamp", "price_p_per_kwh"]].sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch historical Octopus Agile prices.")
    parser.add_argument("--months", type=int, default=12, help="How many months of history to pull.")
    parser.add_argument("--region", type=str, default=None, help="Octopus GSP region letter, e.g. C for London.")
    args = parser.parse_args()

    period_to = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    period_from = period_to - dt.timedelta(days=30 * args.months)

    print(f"Fetching Agile rates from {period_from} to {period_to} (region={args.region or config.OCTOPUS_REGION})...")
    df = fetch_agile_rates(period_from, period_to, region=args.region)

    out_path = config.RAW_DATA_DIR / "agile_prices.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} half-hourly price records to {out_path}")


if __name__ == "__main__":
    main()
