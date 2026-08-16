import numpy as np
import pandas as pd

from src.features.build_features import add_calendar_features, add_lag_features, SLOTS_PER_DAY


def _toy_df(n=48 * 10):
    ts = pd.date_range("2025-01-06", periods=n, freq="30min", tz="UTC")  # 2025-01-06 is a Monday
    price = np.arange(n, dtype=float)  # simple ramp, easy to reason about
    return pd.DataFrame({"timestamp": ts, "price_p_per_kwh": price})


def test_calendar_features_are_cyclical_and_bounded():
    df = add_calendar_features(_toy_df())
    for col in ["slot_sin", "slot_cos", "dow_sin", "dow_cos"]:
        assert df[col].between(-1.0, 1.0).all()
    assert df["is_weekend"].isin([0, 1]).all()
    # 2025-01-06 is a Monday -> not weekend
    assert df.loc[0, "is_weekend"] == 0


def test_lag_1day_matches_value_from_previous_day_same_slot():
    df = add_lag_features(_toy_df())
    # price is a simple ramp (price == row index), so lag_1day at row i
    # should equal i - SLOTS_PER_DAY exactly.
    row = SLOTS_PER_DAY * 3  # well past the warm-up period
    assert df.loc[row, "lag_1day"] == row - SLOTS_PER_DAY


def test_rolling_features_never_include_current_row():
    """Regression test against leakage: shifting rolling stats by one slot
    must mean the current price never contributes to its own features."""
    df = _toy_df()
    df.loc[5, "price_p_per_kwh"] = 999_999  # inject an outlier at row 5
    df = add_lag_features(df)
    # roll_mean_1day at row 5 is computed from rows *before* row 5 only,
    # so it must not be inflated by the outlier we just injected there.
    assert df.loc[5, "roll_mean_1day"] != 999_999
    if not pd.isna(df.loc[5, "roll_mean_1day"]):
        assert df.loc[5, "roll_mean_1day"] < 1000
