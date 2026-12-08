import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import windows  # noqa: E402

RNG = np.random.default_rng(0)


def test_split_bounds_match_paper_config():
    assert windows.split_bounds(6289) == ((0, 3771), (3771, 5028), (5028, 6285))


def test_windows_align_features_and_target():
    V = np.arange(20, dtype=float).reshape(10, 2)  # day d, stock j -> 2d + j
    X, y, starts, stocks = windows.make_windows(V, 0, 10, lags=3)
    assert len(y) == 2 * (10 - 3)
    # first rows: window 0 of stock 0, then window 0 of stock 1
    np.testing.assert_array_equal(X[0], [0, 2, 4])
    assert y[0] == 6 and starts[0] == 0 and stocks[0] == 0
    np.testing.assert_array_equal(X[1], [1, 3, 5])
    assert stocks[1] == 1 and starts[1] == 0
    # the target is always the day right after the most recent lag
    np.testing.assert_array_equal(y, X[:, -1] + 2)


def test_windows_skip_gaps_and_stay_inside_split():
    V = RNG.random((12, 1))
    V[5, 0] = np.nan
    X, y, starts, _ = windows.make_windows(V, 2, 12, lags=2)
    # windows of 3 days inside days 2..11 that avoid day 5: start 2 (days 2-4) and 6..9
    assert starts.tolist() == [2, 6, 7, 8, 9]
    assert (starts >= 2).all() and (starts + 2 <= 11).all()
    assert not np.isnan(X).any() and not np.isnan(y).any()


def test_clip_uses_training_only_and_pooled_bounds():
    Xtr = RNG.random((1000, 5))
    ytr = RNG.random(1000) * 2
    lo, hi = windows.clip_thresholds(Xtr, ytr, clip=1.0)
    assert lo == min(np.percentile(Xtr, 1), np.percentile(ytr, 1))
    assert hi == max(np.percentile(Xtr, 99), np.percentile(ytr, 99))
    X = np.array([[lo, hi], [lo - 1e-9, hi], [lo, hi]])
    y = np.array([lo, lo, hi + 1e-9])
    assert windows.in_bounds(X, y, lo, hi).tolist() == [True, False, False]


def test_scaler_over_pieces_equals_stacked():
    a, b = RNG.random((300, 4)), RNG.random((200, 4))
    mean, std = windows.fit_scaler(a, b)
    stacked = np.vstack([a, b])
    np.testing.assert_allclose(mean, stacked.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(std, stacked.std(axis=0), rtol=1e-12)
    x = np.array([[np.e, 1.0]])
    np.testing.assert_allclose(windows.log_standardize(x, np.zeros(2), np.full(2, 2.0)), [[0.5, 0.0]])


def test_ols_matches_lstsq_and_nmse_scale():
    X = RNG.standard_normal((500, 3))
    y = 1.5 + X @ np.array([0.5, -1.0, 2.0]) + 0.1 * RNG.standard_normal(500)
    beta = windows.fit_ols([(X[:200], y[:200]), (X[200:], y[200:])])
    ref = np.linalg.lstsq(np.hstack([np.ones((500, 1)), X]), y, rcond=None)[0]
    np.testing.assert_allclose(beta, ref, rtol=1e-10)
    assert windows.nmse(y, y) == 0
    assert abs(windows.nmse(y, np.full_like(y, y.mean())) - 1) < 1e-12
