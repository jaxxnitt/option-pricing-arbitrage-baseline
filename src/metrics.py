"""Pricing-error metrics and arbitrage-related shape-violation counts.

All shape checks operate on a price grid `prices[j, i] = C(K[i], T[j])`
with maturities along axis 0 (ascending) and strikes along axis 1 (ascending,
equally spaced for the convexity check).
"""

from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mean_actual = float(np.mean(y_true))
    return {
        "rmse": rmse,
        "mae": float(np.mean(np.abs(err))),
        "max_abs_error": float(np.max(np.abs(err))),
        "mean_actual_price": mean_actual,
        "relative_rmse_pct": 100.0 * rmse / mean_actual,
        "n": int(y_true.size),
    }


def _summary(diffs: np.ndarray, violated: np.ndarray, signed_excess: np.ndarray) -> dict:
    n = int(diffs.size)
    count = int(violated.sum())
    worst = float(signed_excess[violated].max()) if count else 0.0
    return {
        "comparisons": n,
        "violations": count,
        "violation_pct": 100.0 * count / n if n else 0.0,
        "worst_violation_magnitude": worst,
    }


def _check_grid(prices: np.ndarray) -> np.ndarray:
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 2:
        raise ValueError("prices must be a 2-D array [n_maturities, n_strikes]")
    return prices


def monotonicity_violations(prices, tol: float = 1e-8) -> dict:
    """Call price must be non-increasing in strike: C(K[i+1]) - C(K[i]) <= tol.

    Comparisons: n_T * (n_K - 1).
    """
    prices = _check_grid(prices)
    diffs = np.diff(prices, axis=1)          # first forward differences in strike
    violated = diffs > tol
    out = _summary(diffs, violated, diffs)
    out["diffs"] = diffs
    out["mask"] = violated
    return out


def convexity_violations(prices, tol: float = 1e-8) -> dict:
    """Call price must be convex in strike: C(K[i+1]) - 2C(K[i]) + C(K[i-1]) >= -tol.

    Comparisons: n_T * (n_K - 2). Assumes equally spaced strikes.
    """
    prices = _check_grid(prices)
    diffs = prices[:, 2:] - 2.0 * prices[:, 1:-1] + prices[:, :-2]
    violated = diffs < -tol
    out = _summary(diffs, violated, -diffs)
    out["diffs"] = diffs
    out["mask"] = violated
    return out


def calendar_violations(prices, tol: float = 1e-8) -> dict:
    """Call price must be non-decreasing in maturity: C(K, T[j+1]) - C(K, T[j]) >= -tol.

    Valid here because q = 0 and r >= 0. Comparisons: (n_T - 1) * n_K.
    """
    prices = _check_grid(prices)
    diffs = np.diff(prices, axis=0)          # forward differences in maturity
    violated = diffs < -tol
    out = _summary(diffs, violated, -diffs)
    out["diffs"] = diffs
    out["mask"] = violated
    return out


def strip_arrays(result: dict) -> dict:
    """Drop the raw arrays so a violation summary can be serialised to JSON."""
    return {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
