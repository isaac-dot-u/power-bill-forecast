"""
Shared evaluation utilities used by both the sklearn and PyTorch models,
so the two are compared on identical terms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def naive_baseline_predictions(df: pd.DataFrame, target_col: str = "price_p_per_kwh") -> np.ndarray:
    """Seasonal-naive baseline: predict the same slot's price from exactly
    one week ago. Any real model needs to beat this to be worth using."""
    return df["lag_1week"].values if "lag_1week" in df.columns else df[target_col].shift(48 * 7).values


def summarize(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict:
    result = {"model": label, "MAE_p_per_kwh": round(mae(y_true, y_pred), 3), "RMSE_p_per_kwh": round(rmse(y_true, y_pred), 3)}
    print(f"{label:>20s} | MAE: {result['MAE_p_per_kwh']:6.3f}p  RMSE: {result['RMSE_p_per_kwh']:6.3f}p")
    return result
