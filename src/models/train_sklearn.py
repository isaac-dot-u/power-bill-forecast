"""
scikit-learn gradient boosting model for next-day Agile price forecasting.

Uses HistGradientBoostingRegressor (built into sklearn, no extra dependency,
handles NaNs natively, fast on tabular data like this).

Usage:
    python -m src.models.train_sklearn
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV

import config
from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.evaluate import naive_baseline_predictions, summarize
from src.utils.time_series_cv import get_splitter


def load_features() -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED_DATA_DIR / "features.parquet")


def train_test_split_by_time(df: pd.DataFrame, test_fraction: float = 0.15):
    split_idx = int(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def train():
    df = load_features()
    train_df, test_df = train_test_split_by_time(df)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    param_dist = {
        "max_iter": [100, 200, 300],
        "max_depth": [None, 4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 0.1, 1.0],
    }

    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(random_state=config.RANDOM_SEED),
        param_distributions=param_dist,
        n_iter=15,
        cv=get_splitter(n_splits=4),
        scoring="neg_mean_absolute_error",
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    print(f"Best params: {search.best_params_}")

    y_pred = model.predict(X_test)
    baseline_pred = naive_baseline_predictions(test_df)

    results = [
        summarize(y_test.values, y_pred, "GradientBoosting"),
        summarize(y_test.values, baseline_pred, "Naive (1wk-ago)"),
    ]

    out_path = config.MODELS_DIR / "sklearn_gbr.joblib"
    joblib.dump(model, out_path)
    print(f"Saved model -> {out_path}")

    return model, pd.DataFrame(results)


if __name__ == "__main__":
    train()
