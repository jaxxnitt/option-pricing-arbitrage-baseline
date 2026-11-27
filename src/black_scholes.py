"""Analytical Black–Scholes(–Merton) price of a European call option.

    C(S, K, T) = S e^{-qT} N(d1) - K e^{-rT} N(d2)

    d1 = [ln(S/K) + (r - q + sigma^2 / 2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)

where N is the standard normal CDF.

Assumptions: the underlying follows geometric Brownian motion with constant
volatility sigma under the risk-neutral measure; the risk-free rate r and the
continuous dividend yield q are constant; markets are frictionless (no
transaction costs, taxes or borrowing constraints) and trading is continuous;
the option can only be exercised at maturity T.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def bs_call(S, K, T, r, sigma, q=0.0):
    """Vectorised European call price. Arrays broadcast against each other.

    T == 0 returns intrinsic value max(S - K, 0); sigma == 0 returns the
    discounted forward payoff max(S e^{-qT} - K e^{-rT}, 0).
    """
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in (S, K, T, r, sigma, q))
    )
    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("S and K must be positive")
    if np.any(T < 0) or np.any(sigma < 0):
        raise ValueError("T and sigma must be non-negative")

    disc_S = S * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)
    vol_sqrt_t = sigma * np.sqrt(T)
    degenerate = vol_sqrt_t == 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        price = disc_S * ndtr(d1) - disc_K * ndtr(d2)

    price = np.where(degenerate, np.maximum(disc_S - disc_K, 0.0), price)
    return price[()] if price.ndim == 0 else price
