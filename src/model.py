"""Unconstrained feed-forward network for call-price regression.

Input: (strike, maturity), standardised. Output: standardised call price.
No monotonicity, convexity or calendar constraints, and no arbitrage penalty.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class PricingMLP(nn.Module):
    """2 -> 64 -> 64 -> 1 multilayer perceptron with tanh activations."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class Standardizer:
    """z-score transform with statistics fitted on the training data only."""

    def __init__(self, data: np.ndarray):
        data = np.asarray(data, dtype=np.float64)
        self.mean = data.mean(axis=0)
        self.std = data.std(axis=0)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (np.asarray(data, dtype=np.float64) - self.mean) / self.std

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return np.asarray(data, dtype=np.float64) * self.std + self.mean

    def to_dict(self) -> dict:
        return {"mean": np.atleast_1d(self.mean).tolist(),
                "std": np.atleast_1d(self.std).tolist()}


class TrainedPricer:
    """Wraps a trained network with its input/output scalers (prices in raw units)."""

    def __init__(self, model: PricingMLP, x_scaler: Standardizer, y_scaler: Standardizer):
        self.model = model
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler

    @torch.no_grad()
    def predict(self, strikes, maturities) -> np.ndarray:
        strikes, maturities = np.broadcast_arrays(
            np.asarray(strikes, dtype=np.float64), np.asarray(maturities, dtype=np.float64)
        )
        shape = strikes.shape
        x = np.column_stack([strikes.ravel(), maturities.ravel()])
        x_t = torch.from_numpy(self.x_scaler.transform(x))
        self.model.eval()
        y = self.model(x_t).numpy()
        return self.y_scaler.inverse(y).reshape(shape)
