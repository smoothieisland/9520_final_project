import numpy as np
import pandas as pd
import pytest

import metrics
import panel
from synth import make_panel

LAGS, STEP, CLIP = 10, 60, 1.0   # splits [0, 180), [180, 240), [240, 300)


def paper_panel():
    _, v = make_panel()
    T, N = v.shape
    rng = np.random.default_rng(1)
    ret = np.where(np.isnan(v), np.nan, 0.01 * rng.standard_normal((T, N)))
    permnos = np.array([str(10000 + j) for j in range(N)])
    t, j = np.nonzero(~np.isnan(v))
    long = pd.DataFrame({"permno": 10000 + j, "t": t, "var": v[t, j]})
    # build_paper_cache raises if PaperData does not reproduce the pipeline's X and y
    cache = panel.build_paper_cache(path=None, df_long=long, raw=(np.arange(T), permnos, v, ret),
                                    lags=LAGS, step=STEP, clip=CLIP)
    return panel.PaperData(v, ret, np.arange(T), permnos, cache=cache, lags=LAGS, step=STEP), v, cache


D, V, C = paper_panel()


def test_windows_stay_inside_each_split():
    # val and test lose their first LAGS days: the first test target is day 240 + LAGS
    assert D.days("test")[0] == 240 + LAGS - 1 and D.days("test")[-1] == 298
    assert D.days("val")[0] == 180 + LAGS - 1 and D.days("val")[-1] <= 238
    assert D.days("train")[0] == LAGS - 1


def test_kept_rows_lie_inside_the_thresholds_and_others_are_dropped():
    t, j = np.nonzero(D.mask)
    window = V[t[:, None] + np.arange(1 - LAGS, 2), j[:, None]]   # lags and target
    assert np.isfinite(window).all()
    assert (window >= D.lo).all() and (window <= D.hi).all()
    # the negative value on day 30 drops every row whose window contains it
    assert not D.mask[30:30 + LAGS, 3].any() and not D.mask[29, 3]
    # and so does a target outside the thresholds (the look-ahead of the paper's filter)
    out = np.argwhere((V[1:] > D.hi) & np.isfinite(V[1:]))
    assert len(out) and not D.mask[out[:, 0], out[:, 1]].any()


def test_scaler_is_per_lag_and_fit_on_train():
    assert C["x_mean"].shape == (LAGS,) and not np.allclose(C["x_mean"], C["x_mean"][0])


def test_paper_pipeline_is_h1_only():
    with pytest.raises(ValueError):
        panel.get(21, "paper")


def _paper_q1(scores, ret, mask):
    """finNN_code empiricals.py: pd.qcut quintiles, equal-weight Q1, set-based turnover."""
    rows = [(t, j, scores[t, j], ret[t, j]) for t, j in zip(*np.nonzero(mask))]
    df = pd.DataFrame(rows, columns=["date", "permno", "sig_hat", "ret"])
    df["q"] = df.groupby("date")["sig_hat"].transform(lambda x: pd.qcut(x, 5, labels=False) + 1)
    r = df[df.q == 1].groupby("date")["ret"].mean()
    sets = df[df.q == 1].groupby("date")["permno"].apply(set)
    to = []
    for prev, cur in zip(sets.iloc[:-1], sets.iloc[1:]):
        k = len(prev & cur)
        to.append(0.5 * (k * abs(1 / len(cur) - 1 / len(prev)) + (len(cur) - k) / len(cur)
                         + (len(prev) - k) / len(prev)))
    return np.mean(to), r.mean() * 252, r.std() * np.sqrt(252)


def test_quintile_portfolio_matches_the_paper():
    rng = np.random.default_rng(0)
    s = rng.standard_normal((40, 23))
    ret = 0.01 * rng.standard_normal((40, 23))
    m = rng.random((40, 23)) > 0.2
    got = metrics.quintile_portfolio(s, ret, m)
    np.testing.assert_allclose([got["turnover"], got["ann_return"], got["ann_vol"]],
                               _paper_q1(s, ret, m), rtol=1e-12)
