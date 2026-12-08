"""Non-learned volatility forecasts, run through the same rules as the network
(updated_plan.tex). Each fit returns a predictor: days -> (len(days), stocks) forecast
log variance of the next h days.

  trailing : log of the average variance over the last h days (no fitting)
  har      : HAR in logs (Corsi 2009): OLS of the target on the log average variance over
             the last 1, 5, and 22 days, pooled over training stocks and days
  ols      : the paper's OLS benchmark, on the 100 z-scored lags plus a constant
"""

import numpy as np

BASELINES = ("trailing", "har", "ols", "roll22", "roll100", "ewma", "ridge")  # last four: baselines_2025.py
HAR_WINDOWS = (1, 5, 22)
CHUNK = 64


def _har_features(data, days):
    return np.stack([np.ones((len(days), data.mask.shape[1]))]
                    + [data.past_log_mean(days, w) for w in HAR_WINDOWS], axis=-1)


def _ols_features(data, days):
    x = data.features(days)
    return np.concatenate([np.ones(x.shape[:-1] + (1,)), x], axis=-1)


def _fit_pooled(feature_fn, data, train_days, chunk=CHUNK):
    """OLS coefficients from normal equations accumulated over chunks of eligible rows."""
    XtX, Xty = 0.0, 0.0
    for i in range(0, len(train_days), chunk):
        days = train_days[i:i + chunk]
        m = data.mask[days]
        X, y = feature_fn(data, days)[m], data.target(days)[m]
        XtX, Xty = XtX + X.T @ X, Xty + X.T @ y
    return np.linalg.solve(XtX, Xty)


def _predictor(feature_fn, beta, chunk=CHUNK):
    def predict(data, days):
        return np.concatenate([np.nan_to_num(feature_fn(data, days[i:i + chunk])) @ beta
                               for i in range(0, len(days), chunk)])
    return predict


def fit(name, data, train_days):
    """Predictor (data, days) -> forecast log variance, fit on train_days if needed."""
    if name == "trailing":
        return lambda data, days: data.past_log_mean(days, data.h)
    if name == "har":
        return _predictor(_har_features, _fit_pooled(_har_features, data, train_days))
    if name == "ols":
        return _predictor(_ols_features, _fit_pooled(_ols_features, data, train_days))
    if name in BASELINES:
        import baselines_2025
        return baselines_2025.fit(name, data, train_days)
    raise ValueError(f"unknown baseline {name!r}")
