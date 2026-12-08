"""Extra non-learned baselines, with baselines.fit's interface (any panel).

  roll22, roll100 : mean of the last 22 / 100 daily log variances
  ewma            : exponentially weighted mean of the 100 daily log variances (lambda 0.94)
  ridge           : OLS's 100 z-scored lags with an L2 penalty on the slopes; the penalty has
                    the lowest validation MSE on a log grid
trailing, HAR and OLS are in baselines.py. As there, everything is fit on training days only.
"""

import numpy as np

import baselines

EXTRA = ("roll22", "roll100", "ewma", "ridge")
EWMA_LAMBDA = 0.94
RIDGE_GRID = np.logspace(-2, 7, 19)
CHUNK = baselines.CHUNK


def lag_weights(name, lags):
    """Weights on the lags (oldest first) that sum to 1."""
    age = np.arange(lags)[::-1]          # 0 = most recent day
    w = {"roll22": (age < 22) * 1.0, "roll100": (age < 100) * 1.0, "ewma": EWMA_LAMBDA ** age}[name]
    return w / w.sum()


def _log_lags(data, days):
    """(days, stocks, lags) log variance lags; VolData stores them z-scored."""
    return data.log_lags(days) if hasattr(data, "log_lags") else data.features(days) * data.std + data.mean


def _gram(data, days, chunk=CHUNK):
    """[1 X]'[1 X] and [1 X]'y over eligible rows."""
    G, b = 0.0, 0.0
    for i in range(0, len(days), chunk):
        d = days[i:i + chunk]
        m = data.mask[d]
        X, y = baselines._ols_features(data, d)[m], data.target(d)[m]
        G, b = G + X.T @ X, b + X.T @ y
    return G, b


def ridge_beta(G, b, lam):
    """Ridge with an unpenalized intercept (first coefficient)."""
    P = np.eye(len(b)) * lam
    P[0, 0] = 0.0
    return np.linalg.solve(G + P, b)


def _mse(data, days, predictor):
    m = data.mask[days]
    return float(((predictor(data, days) - data.target(days))[m] ** 2).mean())


def fit(name, data, train_days):
    if name == "ridge":
        G, b = _gram(data, train_days)
        val = data.days("val")
        preds = [baselines._predictor(baselines._ols_features, ridge_beta(G, b, lam)) for lam in RIDGE_GRID]
        errs = [_mse(data, val, p) for p in preds]
        i = int(np.argmin(errs))
        print(f"ridge: lambda {RIDGE_GRID[i]:g}" + (" (edge of the grid)" if i in (0, len(errs) - 1) else ""), flush=True)
        return preds[i]
    w = lag_weights(name, data.lags)
    return lambda data, days: np.concatenate([_log_lags(data, days[i:i + CHUNK]) @ w
                                              for i in range(0, len(days), CHUNK)])
