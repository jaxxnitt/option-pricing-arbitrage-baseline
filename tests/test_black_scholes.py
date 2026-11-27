import numpy as np
import pytest

from src.black_scholes import bs_call

S, R, SIGMA = 100.0, 0.03, 0.20


def test_textbook_value():
    # Hull, standard example: S=K=100, T=1, r=5%, sigma=20%, q=0 -> 10.4506
    assert bs_call(100.0, 100.0, 1.0, 0.05, 0.20) == pytest.approx(10.450583572185565, abs=1e-10)


def test_put_call_parity():
    K = np.linspace(60, 140, 17)
    T = 1.3
    call = bs_call(S, K, T, R, SIGMA)
    # put via symmetry: P = K e^{-rT} N(-d2) - S N(-d1); compute from call with sigma -> use
    # independent formula for the put
    from scipy.stats import norm
    d1 = (np.log(S / K) + (R + 0.5 * SIGMA**2) * T) / (SIGMA * np.sqrt(T))
    d2 = d1 - SIGMA * np.sqrt(T)
    put = K * np.exp(-R * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    np.testing.assert_allclose(call - put, S - K * np.exp(-R * T), atol=1e-10)


def test_no_arbitrage_bounds():
    K = np.linspace(1, 300, 500)
    for T in (0.01, 0.25, 1.0, 5.0):
        c = bs_call(S, K, T, R, SIGMA)
        lower = np.maximum(S - K * np.exp(-R * T), 0.0)
        assert np.all(c >= lower - 1e-12)
        assert np.all(c <= S + 1e-12)


def test_zero_maturity_is_intrinsic():
    K = np.array([80.0, 100.0, 120.0])
    np.testing.assert_allclose(bs_call(S, K, 0.0, R, SIGMA), [20.0, 0.0, 0.0])


def test_small_maturity_converges_to_intrinsic():
    K = np.array([80.0, 120.0])
    np.testing.assert_allclose(bs_call(S, K, 1e-8, R, SIGMA), [20.0, 0.0], atol=1e-6)


def test_zero_volatility_is_discounted_forward_payoff():
    K = np.array([80.0, 100.0, 110.0])
    T = 2.0
    expected = np.maximum(S - K * np.exp(-R * T), 0.0)
    np.testing.assert_allclose(bs_call(S, K, T, R, 0.0), expected, atol=1e-12)


def test_limits_in_strike():
    # deep ITM -> S - K e^{-rT}; deep OTM -> 0
    T = 1.0
    assert bs_call(S, 1e-3, T, R, SIGMA) == pytest.approx(S - 1e-3 * np.exp(-R * T), abs=1e-10)
    assert bs_call(S, 1e4, T, R, SIGMA) == pytest.approx(0.0, abs=1e-12)


def test_large_volatility_approaches_spot():
    assert bs_call(S, 100.0, 1.0, R, 50.0) == pytest.approx(S, abs=1e-6)


def test_exact_prices_satisfy_shape_constraints_on_experiment_grid():
    K = np.linspace(60, 140, 801)
    mats = np.array([0.25, 0.6875, 1.125, 1.5625, 2.0])
    C = bs_call(S, K[None, :], mats[:, None], R, SIGMA)
    assert np.all(np.diff(C, axis=1) <= 1e-12)
    assert np.all(C[:, 2:] - 2 * C[:, 1:-1] + C[:, :-2] >= -1e-12)
    assert np.all(np.diff(C, axis=0) >= -1e-12)


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        bs_call(-1.0, 100.0, 1.0, R, SIGMA)
    with pytest.raises(ValueError):
        bs_call(S, 100.0, -1.0, R, SIGMA)
