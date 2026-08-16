# ⚡ Half-Hourly Electricity Price Forecasting & Home Energy Optimizer

Forecasts next-day UK electricity prices (Octopus Energy's Agile tariff — real
half-hourly wholesale-linked pricing) and turns that forecast into concrete
advice: *when should I run the dishwasher / charge the car?*

Built to show both classical ML and deep learning applied to the same
real-world time-series problem, plus the "last mile" step most portfolio
projects skip — going from a forecast to an actual decision.

## Why this project

- **Real, freely available data** — Octopus Energy's tariff API and
  Open-Meteo's weather archive are both public with no API key required.
- **A genuinely hard time-series problem** — strong daily/weekly seasonality,
  weather-driven volatility, and real behavioural stakes (get it wrong and
  you pay more).
- **Two modeling approaches on identical data** — a feature-engineered
  gradient boosting model (scikit-learn) vs. a sequence model (PyTorch LSTM)
  — so the project demonstrates judgment about *when* each approach is
  appropriate, not just that you can call `.fit()`.
- **A decision layer, not just a metric** — the optimizer converts a price
  curve into a recommended appliance schedule, which is the actual point of
  forecasting prices in the first place.

## Project structure

```
config.py                      # paths, region, API endpoints, model constants
src/
  data/
    fetch_octopus.py           # pull historical Agile half-hourly prices
    fetch_weather.py           # pull matching historical weather (Open-Meteo)
    build_dataset.py           # merge + clean into one modeling table
  features/
    build_features.py          # lag/rolling/calendar features (leakage-safe)
  models/
    train_sklearn.py           # HistGradientBoostingRegressor + time-series CV
    lstm_model.py               # PyTorch LSTM architecture
    train_pytorch.py           # LSTM training loop
    evaluate.py                 # shared metrics + naive seasonal baseline
  optimizer/
    schedule_optimizer.py      # forecast -> "run it at this time" recommendation
  utils/
    time_series_cv.py          # explicit time-series-safe CV splitter
app/
  dashboard.py                  # Streamlit UI: forecast chart + scheduler
tests/
  test_features.py              # regression tests against feature leakage
  test_optimizer.py             # correctness tests for the scheduler
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Open `config.py` and set `OCTOPUS_REGION` to your GSP region letter (find
yours by searching "Octopus Agile region code" + your postcode).

## Running the pipeline

```bash
# 1. Pull data (12 months recommended — more history = better weekly/seasonal signal)
python -m src.data.fetch_octopus --months 12
python -m src.data.fetch_weather --months 12

# 2. Merge and build features
python -m src.data.build_dataset
python -m src.features.build_features

# 3. Train both models
python -m src.models.train_sklearn
python -m src.models.train_pytorch --epochs 30

# 4. Launch the dashboard
streamlit run app/dashboard.py
```

Run the tests any time with `pytest tests/ -v`.

## Design notes worth reading before you extend this

- **No leakage, by construction.** Every lag/rolling feature is shifted so
  the current slot's own price never contributes to its own features
  (`tests/test_features.py` has a regression test that injects an outlier
  and checks it doesn't leak into the rolling stats). Cross-validation uses
  `TimeSeriesSplit`, never a random shuffle — shuffling here would let the
  model "see the future."
- **The naive seasonal baseline matters.** `evaluate.naive_baseline_predictions`
  just predicts "same slot, one week ago." Any model that doesn't clearly
  beat this isn't adding value — report this number alongside your model's,
  not instead of it.
- **Gradient boosting vs. LSTM is a genuine trade-off here, not a coin flip.**
  On a few months of half-hourly data, the tabular gradient boosting model
  will likely out-perform the LSTM — sequence models are data-hungry, and a
  well-engineered lag feature often captures what an LSTM would otherwise
  have to learn from scratch. The LSTM tends to catch up (and can pull ahead
  on subtler patterns) once you're training on a full year or more. That
  gap — and being able to explain *why* it exists — is a better interview
  talking point than either model's score in isolation.
- **The optimiser is the point.** `find_cheapest_window` is a plain sliding-
  window search — no need to over-engineer it — but `recommend_schedule`
  shows you can reason about *constraints* (multiple appliances, no
  overlapping runs) rather than stopping at a single-appliance lookup.

## Ideas for extending it further

- Add day-ahead weather *forecasts* (not just historical/archive weather) so
  the dashboard predicts tomorrow using tomorrow's actual forecast inputs.
- Swap the greedy scheduler for a proper `scipy.optimize.linprog` /
  OR-Tools formulation once you have appliances with genuinely competing
  constraints (e.g. shared circuit capacity).
- Pull your own smart-meter consumption (via the authenticated Octopus API)
  to report actual £ saved, not just avg p/kWh of the chosen slot.
- Add a National Grid ESO carbon-intensity feed and optimize for "cheapest
  AND greenest" rather than price alone.
