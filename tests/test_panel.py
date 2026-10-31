import numpy as np
import pytest

import panel
from synth import BOUNDS, H, LAGS, make_panel

D, V = make_panel()


def test_winsorizing_uses_training_values_only():
    tr = V[:180][~np.isnan(V[:180])]
    assert D.lo == np.percentile(tr, 1.0) and D.hi == np.percentile(tr, 99.0)
    assert D.lo > 0
    assert D.vc[30, 3] == D.lo  # the negative value is clipped up and becomes loggable
    ok = ~np.isnan(D.vc)
    assert (D.vc[ok] >= D.lo).all() and (D.vc[ok] <= D.hi).all()
    with pytest.raises(ValueError):
        panel.VolData(V, V, H, bounds=BOUNDS, lags=LAGS, clip=0.0)  # min is negative


def test_target_is_log_mean_of_next_h_days():
    t, j = 120, 5
    np.testing.assert_allclose(D.log_target[t, j], np.log(D.vc[t + 1:t + 1 + H, j].mean()))
    # a stock that leaves is scored on the days it has, then has no target
    np.testing.assert_allclose(D.log_target[199, 1], np.log(D.vc[200, 1]))
    assert np.isnan(D.log_target[200, 1]) and not D.mask[200, 1]


def test_features_align_and_mask():
    days = np.array([60, 150])
    X = D.features(days)
    assert X.shape == (2, V.shape[1], LAGS)
    np.testing.assert_allclose(X[1, 7], D.z[150 - LAGS + 1:151, 7])  # most recent lag last
    np.testing.assert_allclose(X[1, 7, -1], (np.log(D.vc[150, 7]) - D.mean) / D.std)
    # stock 0 joins on day 50: eligible from day 50 + LAGS - 1 on
    assert not D.mask[50 + LAGS - 2, 0] and D.mask[50 + LAGS - 1, 0]
    # a missing day removes the stock until it is LAGS days back
    assert not D.mask[100:100 + LAGS, 2].any() and D.mask[100 + LAGS, 2]
    x55 = D.features(np.array([55]))[0, 0]  # lags of days 46..55; stock 0 has no 46..49
    assert (x55[:4] == 0).all() and (x55[4:] != 0).all()
    assert not np.isnan(D.features(D.days("train"))).any()


def test_decision_days_keep_targets_inside_split():
    for split, (a, b) in zip(panel.SPLITS, BOUNDS):
        d = D.days(split)
        assert d[0] == max(a, LAGS - 1) and d[-1] + H == b - 1
    full = D.days("train")
    np.testing.assert_array_equal(D.days("train", frac=0.5), full[len(full) - len(full) // 2:])
    np.testing.assert_array_equal(D.days("train", stride=4), full[::4])


def test_past_log_mean():
    np.testing.assert_allclose(D.past_log_mean(np.array([150]), 5)[0, 4],
                               np.log(D.vc[146:151, 4].mean()))


def test_correlation():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((400, 6)) @ rng.standard_normal((6, 6))
    R, rho = panel.correlation(X, 0, 400, shrink=0.0)
    np.testing.assert_allclose(R, np.corrcoef(X, rowvar=False), atol=1e-9)
    R1, rho1 = panel.correlation(X, 0, 400, shrink=1.0)
    off = R1[~np.eye(6, dtype=bool)]
    np.testing.assert_allclose(off, rho1, atol=1e-9)
    # a stock with too few observations gets the average correlation
    X[:390, 2] = np.nan
    R2, rho2 = panel.correlation(X, 0, 400, shrink=0.3)
    np.testing.assert_allclose(R2[2, [0, 1, 3]], rho2, atol=1e-6)
    for M in (R, R1, R2):
        np.testing.assert_allclose(np.diag(M), 1)
        np.testing.assert_allclose(M, M.T)
        assert np.linalg.eigvalsh(M).min() > 0


def test_split_correlations_use_only_past_returns():
    R_val = D.correlation("val")[0]
    np.testing.assert_allclose(R_val, panel.correlation(D.ret, 0, 180)[0])  # 252 > 180 days
    R_tr = D.correlation("train")[0]
    np.testing.assert_allclose(R_tr, panel.correlation(D.ret, 0, 180)[0])
