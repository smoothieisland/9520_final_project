"""Small synthetic panels for tests, with the real data's irregularities."""

import numpy as np

import panel

BOUNDS = ((0, 180), (180, 240), (240, 300))
LAGS, H = 10, 3


def make_panel(T=300, N=12, h=H, seed=0, lags=LAGS):
    """(VolData, raw v): persistent log variance around stock-specific levels, plus a
    stock that joins late, one that leaves, a missing day, and a negative variance."""
    rng = np.random.default_rng(seed)
    level = np.log(0.04) + 0.5 * rng.standard_normal(N)
    x = np.empty((T, N))
    x[0] = level
    for t in range(1, T):
        x[t] = level + 0.9 * (x[t - 1] - level) + 0.3 * rng.standard_normal(N)
    v = np.exp(x)
    ret = np.sqrt(v / 252) * rng.standard_normal((T, N))
    v[:50, 0] = np.nan   # stock 0 joins on day 50
    v[201:, 1] = np.nan  # stock 1 leaves after day 200
    v[100, 2] = np.nan   # a missing day
    v[30, 3] = -0.01     # a negative Garman-Klass value
    ret[np.isnan(v)] = np.nan
    return panel.VolData(v, ret, h, bounds=BOUNDS, lags=lags, clip=1.0), v


def random_corr(n, seed=0):
    """A well-conditioned correlation matrix with mostly positive correlations."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, 3)) * 0.6 + 0.3
    C = B @ B.T + np.diag(rng.uniform(0.5, 1.5, n))
    d = np.sqrt(np.diag(C))
    return C / d[:, None] / d[None, :]
