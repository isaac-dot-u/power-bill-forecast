"""
Central configuration for the project.

Edit OCTOPUS_REGION to match your GSP (Grid Supply Point) region letter.
You can find yours by searching "Octopus Agile region code [your postcode]"
or by looking at the region list at:
https://api.octopus.energy/v1/industry/grid-supply-points/
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models_saved"

for d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Octopus Agile ------------------------------------------------------
# Region letter -> approximate lat/lon used for the matching weather pull.
# Fill in / adjust the ones you care about. "C" = London.
REGION_COORDS = {
    "A": (55.86, -4.25),   # Eastern England (example placeholder)
    "C": (51.51, -0.13),   # London
    "H": (52.63, -1.13),   # Midlands (example placeholder)
}

OCTOPUS_REGION = "C"  # <-- change to your region letter
OCTOPUS_BASE_URL = "https://api.octopus.energy/v1"
OCTOPUS_PRODUCTS_URL = f"{OCTOPUS_BASE_URL}/products/"

# --- Weather (Open-Meteo, free, no API key) -----------------------------
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_HOURLY_VARS = ["temperature_2m", "wind_speed_10m", "cloud_cover"]

# --- Modeling -------------------------------------------------------------
SLOTS_PER_DAY = 48  # half-hourly
LOOKBACK_SLOTS = 336  # 7 days of history used as model input (7 * 48)
FORECAST_HORIZON = 48  # predict the next full day

RANDOM_SEED = 42
