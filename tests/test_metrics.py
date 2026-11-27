import numpy as np
import pytest

from src.metrics import (
    calendar_violations,
    convexity_violations,
    monotonicity_violations,
    regression_metrics,
)

TOL = 1e-8


def test_monotonicity_counts_only_increases_above_tol():
    prices = np.array([
        [10.0, 9.0, 9.5, 8.0, 8.0 + 5e-9],   # one clear increase, one within tol
        [5.0, 4.0, 3.0, 2.0, 1.0],            # clean
    ])
    r = monotonicity_violations(prices, TOL)
    assert r["comparisons"] == 2 * 4
    assert r["violations"] == 1
    assert r["mask"][0].tolist() == [False, True, False, False]
    assert r["worst_violation_magnitude"] == pytest.approx(0.5)
    assert r["violation_pct"] == pytest.approx(100 / 8)


def test_convexity_detects_concave_kink():
    prices = np.array([[4.0, 3.0, 2.0, 1.5, 0.5]])
    # second diffs: 4-6+2=0, 3-4+1.5=0.5, 2-3+0.5=-0.5
    r = convexity_violations(prices, TOL)
    assert r["comparisons"] == 3
    np.testing.assert_allclose(r["diffs"][0], [0.0, 0.5, -0.5])
    assert r["violations"] == 1
    assert r["mask"][0].tolist() == [False, False, True]
    assert r["worst_violation_magnitude"] == pytest.approx(0.5)


def test_convexity_linear_prices_within_tolerance_not_flagged():
    prices = np.linspace(40, 0, 11)[None, :] + np.array([[0, 0, 0, -5e-9, 0, 0, 0, 0, 0, 0, 0]])
    assert convexity_violations(prices, TOL)["violations"] == 0
    assert convexity_violations(prices, 0.0)["violations"] > 0


def test_calendar_detects_price_drop_with_maturity():
    prices = np.array([
        [1.0, 2.0, 3.0],
        [1.5, 1.9, 3.0],   # drop at strike index 1
        [2.0, 2.5, 3.0 - 1e-9],  # drop within tolerance at index 2
    ])
    r = calendar_violations(prices, TOL)
    assert r["comparisons"] == 2 * 3
    assert r["violations"] == 1
    assert r["mask"].tolist() == [[False, True, False], [False, False, False]]
    assert r["worst_violation_magnitude"] == pytest.approx(0.1)


def test_comparison_counts_match_experiment_grid():
    grid = np.zeros((5, 801))
    assert monotonicity_violations(grid)["comparisons"] == 4000
    assert convexity_violations(grid)["comparisons"] == 3995
    assert calendar_violations(grid)["comparisons"] == 3204
    # constant prices satisfy all three conditions exactly
    for f in (monotonicity_violations, convexity_violations, calendar_violations):
        assert f(grid)["violations"] == 0


def test_shape_checks_reject_non_2d():
    with pytest.raises(ValueError):
        monotonicity_violations(np.zeros(5))


def test_regression_metrics():
    m = regression_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 6.0])
    assert m["rmse"] == pytest.approx(1.0)
    assert m["mae"] == pytest.approx(0.5)
    assert m["mean_actual_price"] == pytest.approx(2.5)
    assert m["relative_rmse_pct"] == pytest.approx(40.0)
