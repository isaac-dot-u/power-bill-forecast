"""
A thin, explicit wrapper around sklearn's TimeSeriesSplit.

Why this matters for this project: shuffling a k-fold split on time-series
data lets the model "see the future" during training (e.g. train on Tuesday,
validate on Monday), which silently inflates validation scores. Every split
here keeps validation folds strictly *after* their training data in time.
"""

from __future__ import annotations

from sklearn.model_selection import TimeSeriesSplit


def get_splitter(n_splits: int = 5, test_size: int | None = None) -> TimeSeriesSplit:
    """Return an expanding-window splitter.

    test_size: number of rows in each validation fold (e.g. 48 * 30 for
    roughly a month of half-hourly data). Leave as None to let sklearn pick
    an even split.
    """
    return TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
