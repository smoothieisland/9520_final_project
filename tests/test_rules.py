import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import rules  # noqa: E402
from synth import random_corr  # noqa: E402

N = 25
R = random_corr(N)


def test_bottomk_weights_and_tie_breaking():
    rule = rules.BottomK(5)
    s = np.random.default_rng(0).standard_normal((100, N))
    w = rule.weights(s)
    np.testing.assert_allclose(w.sum(-1), 1)
    assert ((w > 0).sum(-1) == 5).all()
    bottom = np.argsort(s, axis=-1)[:, :5]
    assert (np.take_along_axis(w, bottom, -1) == 0.2).all()
    # all tied: the five lowest indices
    np.testing.assert_array_equal(rule.weights(np.zeros((1, N)))[0, :5], 0.2)


def test_bottomk_invariant_to_increasing_transforms():
    # P1: forecasting log variance, variance, or volatility gives the same portfolio
    rule = rules.BottomK(5)
    log_v = np.log(0.04) + 0.5 * np.random.default_rng(1).standard_normal((200, N))
    for f in (np.exp, lambda x: np.exp(x / 2), lambda x: 3 * x - 7, lambda x: x ** 3, np.arctan):
        np.testing.assert_array_equal(rule.weights(f(log_v)), rule.weights(log_v))


def test_bottomk_mask():
    rng = np.random.default_rng(2)
    rule = rules.BottomK(5)
    s = rng.standard_normal((50, N))
    mask = rng.random((50, N)) < 0.7
    mask[:, :6] = True  # at least k eligible every day
    s_nan = np.where(mask, s, np.nan)  # ineligible scores may be NaN
    w = rule.weights(s_nan, mask)
    assert (w[~mask] == 0).all()
    np.testing.assert_array_equal(w, rule.weights(np.where(mask, s, np.inf)))
    # same as acting on each day's eligible stocks alone
    for d in range(5):
        sub = rule.weights(s[d, mask[d]][None])[0]
        np.testing.assert_array_equal(w[d, mask[d]], sub)
    base = rule.baseline(N, mask)
    np.testing.assert_allclose(base.sum(-1), 1)
    assert (base[~mask] == 0).all()
    with pytest.raises(ValueError):
        rule.weights(s, np.zeros_like(mask))  # fewer than k eligible
    with pytest.raises(ValueError):
        rule.weights(np.where(mask, np.nan, s), mask)  # NaN score for an eligible stock


def test_bottomk_utility():
    rng = np.random.default_rng(3)
    sigma = np.exp(rng.standard_normal((10, N)) / 2)
    rule = rules.BottomK(5)
    w = rule.weights(sigma)
    np.testing.assert_allclose(rule.utility(w, sigma), -(w * sigma).sum(-1))
    # NaN targets where nothing is held are ignored
    mask = np.ones_like(w, dtype=bool)
    mask[:, -1] = False
    w = rule.weights(sigma, mask)
    np.testing.assert_allclose(rule.utility(w, np.where(mask, sigma, np.nan)),
                               -(w * sigma).sum(-1))


def _sigma(days, seed):
    return np.exp(np.log(0.2) + 0.4 * np.random.default_rng(seed).standard_normal((days, N)))


def test_minvar_matches_scipy_and_is_feasible():
    rule = rules.MinVar(R)
    sig = _sigma(3, 4)
    w = rule.weights(sig)
    np.testing.assert_allclose(w.sum(-1), 1)
    assert (w >= 0).all()
    for i in range(3):
        S = sig[i, :, None] * R * sig[i, None, :]
        ref = minimize(lambda x: x @ S @ x, np.full(N, 1 / N), jac=lambda x: 2 * S @ x,
                       bounds=[(0, 1)] * N, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                       method="SLSQP", options={"ftol": 1e-15, "maxiter": 500}).x
        assert w[i] @ S @ w[i] <= ref @ S @ ref + 1e-12
        np.testing.assert_allclose(w[i], ref, atol=1e-4)


def test_minvar_scale_invariant_not_power_invariant():
    # P2: a common rescaling of the forecasts leaves the portfolio unchanged; a power does not
    rule = rules.MinVar(R)
    sig = _sigma(20, 5)
    w = rule.weights(sig)
    np.testing.assert_allclose(rule.weights(3.7 * sig), w, atol=1e-12)
    assert np.abs(rule.weights(sig ** 2) - w).max() > 0.05


def test_minvar_mask_baseline_and_utility():
    rng = np.random.default_rng(6)
    rule = rules.MinVar(R)
    sig = _sigma(5, 7)
    mask = rng.random((5, N)) < 0.7
    w = rule.weights(np.where(mask, sig, np.nan), mask)
    assert (w[~mask] == 0).all()
    for i in range(5):
        a = mask[i]
        np.testing.assert_allclose(w[i, a], rules.MinVar(R[a][:, a]).weights(sig[i, a]), atol=1e-10)
    # baseline: equal forecasts, which depends on R only
    np.testing.assert_allclose(rule.baseline(N), rule.weights(np.ones(N)))
    np.testing.assert_allclose(rule.baseline(N, mask), rule.weights(np.ones((5, N)), mask))
    # utility: minus the portfolio variance under the realized volatilities
    u = rule.utility(w, np.where(mask, sig, np.nan))
    np.testing.assert_allclose(u, [-(w[i] * sig[i]) @ R @ (w[i] * sig[i]) for i in range(5)])
    with pytest.raises(ValueError):
        rule.weights(np.where(mask, -sig, sig), mask)  # volatility must be positive
