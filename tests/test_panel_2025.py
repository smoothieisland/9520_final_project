import numpy as np
import pandas as pd
import pytest

import baselines
import baselines_2025
import experiment
import panel
import panel_2025
import rules
import windows
from synth import make_panel

LAGS, STEP, CLIP = 10, 60, 1.0


def raw():
    _, v = make_panel()
    T, N = v.shape
    rng = np.random.default_rng(1)
    ret = np.where(np.isnan(v), np.nan, 0.01 * rng.standard_normal((T, N)))
    return np.arange(T), np.array([str(10000 + j) for j in range(N)]), v, ret


def build(v=None):
    dates, permnos, v0, ret = raw()
    v = v0 if v is None else v
    return panel_2025.Panel2025(v, ret, dates, permnos, windows.split_bounds(len(v), step=STEP), lags=LAGS, clip=CLIP)


D = build()
V = raw()[2]


def test_train_and_val_match_the_grids_pipeline():
    """Same rows, thresholds, features and targets as PaperData on train and val, and the
    same test rows as PaperData once filtered (on the days PaperData has)."""
    dates, permnos, v, ret = raw()
    t, j = np.nonzero(~np.isnan(v))
    long = pd.DataFrame({"permno": 10000 + j, "t": t, "var": v[t, j]})
    cache = panel.build_paper_cache(path=None, df_long=long, raw=(dates, permnos, v, ret), lags=LAGS, step=STEP, clip=CLIP)
    P = panel.PaperData(v, ret, dates, permnos, cache=cache, lags=LAGS, step=STEP)
    np.testing.assert_allclose([D.lo, D.hi], [P.lo, P.hi], rtol=1e-12)
    np.testing.assert_allclose(D.x_mean, P.x_mean, rtol=1e-10)
    np.testing.assert_allclose(D.x_std, P.x_std, rtol=1e-10)
    for s in ("train", "val"):
        np.testing.assert_array_equal(D.days(s), P.days(s))
        days = D.days(s)
        np.testing.assert_array_equal(D.mask[days], P.mask[days])
        m = D.mask[days]
        np.testing.assert_allclose(D.features(days)[m], P.features(days)[m], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(D.target(days)[m], P.target(days)[m], rtol=1e-12)
    days = P.days("test")
    np.testing.assert_array_equal(D.filtered().mask[days], P.mask[days])


def test_weighted_percentile_equals_numpy():
    rng = np.random.default_rng(0)
    x, c = rng.standard_normal(500), rng.integers(1, 9, 500)
    for q in (0, 0.1, 37.3, 99.9, 100):
        np.testing.assert_allclose(panel_2025.weighted_percentile(x, c, q), np.percentile(np.repeat(x, c), q), rtol=1e-12)


def test_test_rows_are_all_complete_rows_and_lags_reach_back():
    a, b = D.bounds["test"]
    want = np.zeros_like(D.mask)
    for t in range(a, b):                               # target day
        want[t - 1] = ~np.isnan(V[t - LAGS:t + 1]).any(0)
    days = D.days("test")
    np.testing.assert_array_equal(D.mask[days], want[days])
    assert days[0] == a - 1 and days[-1] == b - 2       # first target is the first test day


def test_capping_flooring_and_the_filter():
    v = V.copy()
    v[260, 5], v[270, 6] = -0.5, 1e6                    # extreme values on test days
    d = build(v)
    np.testing.assert_allclose([d.lo, d.hi], [D.lo, D.hi])   # thresholds come from train only
    assert np.isclose(d.target([259])[0, 5], np.log(d.lo))   # floored
    assert np.isclose(d.target([269])[0, 6], np.log(1e6))    # not capped
    lags = d.log_lags([262, 272])
    assert np.isclose(lags[0, 5].min(), np.log(d.lo)) and np.isclose(lags[1, 6].max(), np.log(d.hi))
    f = d.filtered()
    for t0, j in ((260, 5), (270, 6)):
        assert d.mask[t0 - 1:t0 + LAGS, j].all()             # kept as target and as lag
        assert not f.mask[t0 - 1:t0 + LAGS, j].any()         # dropped as target and as lag
    assert (d.n_floored, d.n_above) == (D.n_floored + 1, D.n_above + 1)
    assert not np.isnan(d.features(d.days("test"))).any()


def test_split_bounds_by_date():
    dates = pd.bdate_range("2022-12-28", "2025-01-06")
    (a0, a1), (b0, b1), (c0, c1) = panel_2025.split_bounds(dates)
    assert dates[a1 - 1].year == 2022 and dates[b0].year == 2023
    assert dates[b1 - 1].year == 2024 and dates[c0] == pd.Timestamp("2025-01-01") and c1 == len(dates)
    with pytest.raises(ValueError):
        panel_2025.split_bounds(dates[:-10])


def test_extra_baselines():
    w = baselines_2025.lag_weights("ewma", 100)
    assert np.isclose(w.sum(), 1) and w.argmax() == 99 and np.allclose(w[:-1] / w[1:], 0.94)
    assert (baselines_2025.lag_weights("roll22", 100)[-22:] > 0).all() and (baselines_2025.lag_weights("roll22", 100) > 0).sum() == 22
    tr, te = D.days("train"), D.days("test")
    m = D.mask[te]
    np.testing.assert_allclose(baselines.fit("roll100", D, tr)(D, te)[m], D.log_lags(te).mean(-1)[m])
    G, b = baselines_2025._gram(D, tr)
    ols = baselines._fit_pooled(baselines._ols_features, D, tr)
    np.testing.assert_allclose(baselines_2025.ridge_beta(G, b, 1e-9), ols, rtol=1e-5)
    big = baselines_2025.ridge_beta(G, b, 1e14)
    assert np.abs(big[1:]).max() < 1e-6 and np.isclose(big[0], D.target(tr)[D.mask[tr]].mean())   # intercept unpenalized
    for name in baselines.BASELINES:
        assert np.isfinite(baselines.fit(name, D, tr)(D, te)[m]).all(), name


def test_run_one_scores_the_unfiltered_test_rows(monkeypatch, tmp_path):
    monkeypatch.setitem(panel_2025._CACHE, "panel", D)
    cfg = {"seed": 0, "h": 1, "rule": "bottomk", "k": 3, "loss": "har", "pipeline": "test2025", "forecast_dir": str(tmp_path)}
    out = experiment.run_one(cfg)
    F = np.load(tmp_path / out["forecast_file"])
    np.testing.assert_array_equal(~np.isnan(F), D.mask[D.days("test")])   # every complete test row is saved
    assert np.isfinite([out[k] for k in ("test_nmse_cal", "test_norm_regret", "test_turnover", "test_sharpe")]).all()
