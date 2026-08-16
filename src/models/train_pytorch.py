"""
Train the PyTorch LSTM forecaster.

Unlike the sklearn model (which relies on hand-built lag features), the LSTM
is given a raw sequence of (price, weather, calendar) for the past
LOOKBACK_SLOTS half-hours and learns the temporal structure itself. This is
deliberate — it's the cleanest way to show the contrast between classical
feature-engineered ML and a sequence model on the same problem.

Usage:
    python -m src.models.train_pytorch --epochs 30
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import config
from src.features.build_features import add_calendar_features
from src.models.evaluate import mae, rmse
from src.models.lstm_model import PriceLSTM

INPUT_COLUMNS = [
    "price_p_per_kwh", "temperature_2m", "wind_speed_10m", "cloud_cover",
    "slot_sin", "slot_cos", "dow_sin", "dow_cos", "is_weekend",
]


class WindowedPriceDataset(Dataset):
    """Slides a fixed-length lookback window across the series, pairing each
    window with the following `horizon` price values as the target."""

    def __init__(self, df: pd.DataFrame, lookback: int, horizon: int):
        values = df[INPUT_COLUMNS].values.astype(np.float32)
        prices = df["price_p_per_kwh"].values.astype(np.float32)

        self.X, self.y = [], []
        n = len(df)
        for start in range(0, n - lookback - horizon + 1, horizon):  # stride by horizon to limit overlap/redundancy
            end = start + lookback
            self.X.append(values[start:end])
            self.y.append(prices[end:end + horizon])
        self.X = np.stack(self.X)
        self.y = np.stack(self.y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])


def normalize(train_df: pd.DataFrame, *other_dfs: pd.DataFrame):
    """Fit mean/std on train only, apply to all splits (avoids leakage)."""
    stats = {}
    normed = [train_df.copy()]
    for col in INPUT_COLUMNS:
        mu, sigma = train_df[col].mean(), train_df[col].std() + 1e-8
        stats[col] = (mu, sigma)
        normed[0][col] = (normed[0][col] - mu) / sigma

    for df in other_dfs:
        df = df.copy()
        for col in INPUT_COLUMNS:
            mu, sigma = stats[col]
            df[col] = (df[col] - mu) / sigma
        normed.append(df)

    price_mu, price_sigma = stats["price_p_per_kwh"]
    return (*normed, price_mu, price_sigma)


def train(epochs: int = 30, batch_size: int = 64, lr: float = 1e-3):
    torch.manual_seed(config.RANDOM_SEED)

    raw = pd.read_parquet(config.PROCESSED_DATA_DIR / "dataset.parquet")
    raw = add_calendar_features(raw)

    split_idx = int(len(raw) * 0.85)
    train_df, test_df = raw.iloc[:split_idx].copy(), raw.iloc[split_idx:].copy()
    train_df, test_df, price_mu, price_sigma = normalize(train_df, test_df)

    train_ds = WindowedPriceDataset(train_df, config.LOOKBACK_SLOTS, config.FORECAST_HORIZON)
    test_ds = WindowedPriceDataset(test_df, config.LOOKBACK_SLOTS, config.FORECAST_HORIZON)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PriceLSTM(n_features=len(INPUT_COLUMNS), horizon=config.FORECAST_HORIZON).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X.size(0)
        train_loss /= len(train_ds)

        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                all_pred, all_true = [], []
                for X, y in test_loader:
                    X = X.to(device)
                    pred = model(X).cpu().numpy()
                    all_pred.append(pred)
                    all_true.append(y.numpy())
                all_pred = np.concatenate(all_pred).ravel() * price_sigma + price_mu
                all_true = np.concatenate(all_true).ravel() * price_sigma + price_mu
                print(f"Epoch {epoch:3d} | train MSE(norm): {train_loss:.4f} | "
                      f"val MAE: {mae(all_true, all_pred):.3f}p | val RMSE: {rmse(all_true, all_pred):.3f}p")

    out_path = config.MODELS_DIR / "lstm_forecaster.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "input_columns": INPUT_COLUMNS,
        "price_mu": price_mu,
        "price_sigma": price_sigma,
        "lookback": config.LOOKBACK_SLOTS,
        "horizon": config.FORECAST_HORIZON,
    }, out_path)
    print(f"Saved model -> {out_path}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    train(epochs=args.epochs)
