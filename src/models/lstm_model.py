"""
A small LSTM that consumes a window of past half-hourly (price + features)
and predicts the next FORECAST_HORIZON slots in one shot.

Kept deliberately simple (single LSTM layer + linear head) — the point of
this file, for a portfolio, is to show you can build and train a sequence
model correctly (proper windowing, no leakage, sensible loss), not to chase
state-of-the-art architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PriceLSTM(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, horizon: int = 48, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, lookback_slots, n_features)
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch, hidden_size) — final layer's hidden state
        return self.head(last_hidden)  # (batch, horizon)
