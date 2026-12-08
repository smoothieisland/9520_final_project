"""Evaluation metrics. Inputs are arrays (days x n); outputs are averages over days.

Units follow updated_plan.tex: forecasts s_hat and targets log_v are log variance
(annualized, natural log), sigma = exp(log_v / 2) is annualized volatility in decimals
(multiply by 100 for volatility points). Decision metrics score the model's and the
oracle's portfolios with the same realized target, so regret is hindsight regret.

`mask` (bool, same shape) marks the stocks eligible on each day; None means all are.
Targets may be NaN outside the mask.
"""

import numpy as np


def _eligible(shape, mask):
    return np.ones(shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)


def _kw(mask):
    return {} if mask is None else {"mask": mask}


def decision_metrics(rule, scores, target, mask=None):
    """Hindsight regret of acting on `scores` instead of the realized `target`.

    target is what rule.utility scores: realized volatility sigma for bottom-k.
    regret      = U(w(target); target) - U(w(scores); target), averaged over days
    oracle_edge = U(w(target); target) - U(baseline; target), the most any forecast can add
    norm_regret = regret / oracle_edge (ratio of averages); 0 = oracle, 1 = no forecast
    """
    kw = _kw(mask)
    u_model = rule.utility(rule.weights(scores, **kw), target)
    u_oracle = rule.utility(rule.weights(target, **kw), target)
    u_base = rule.utility(rule.baseline(target.shape[-1], **kw), target)
    regret = (u_oracle - u_model).mean()
    edge = (u_oracle - u_base).mean()
    return {"regret": float(regret), "oracle_edge": float(edge),
            "norm_regret": float(regret / edge), "utility": float(u_model.mean())}


def realized_utility(rule, scores, target, mask=None):
    """Average utility of the rule's portfolios at the realized target (usable on validation)."""
    return float(rule.utility(rule.weights(scores, **_kw(mask)), target).mean())


def mse(s_hat, log_v, mask=None):
    """MSE on log variance, pooled over eligible stocks and days."""
    ok = _eligible(log_v.shape, mask)
    return float(((s_hat - log_v)[ok] ** 2).mean())


def nmse(s_hat, log_v, mask=None):
    """MSE / Var(log_v), pooled: the paper's NMSE, which is the same in its standardized
    log space because both terms scale by the same constant."""
    ok = _eligible(log_v.shape, mask)
    return mse(s_hat, log_v, mask) / float(log_v[ok].var())


def qlike(s_hat, log_v, mask=None):
    """QLIKE on variance, v / h - log(v / h) - 1 with h = exp(s_hat): zero at h = v, and it
    ranks forecasts consistently when v is a noisy proxy of the true variance (Patton 2011)."""
    ok = _eligible(log_v.shape, mask)
    d = (log_v - s_hat)[ok]  # log(v / h)
    return float((np.exp(d) - d - 1).mean())


def _ranks(a, ok):
    """Per-day ranks 0..m-1 among eligible entries (ties broken by index); others last."""
    return np.argsort(np.argsort(np.where(ok, a, np.inf), axis=-1, kind="stable"),
                      axis=-1).astype(float)


def rank_corr(scores, target, mask=None):
    """Spearman correlation across eligible stocks, per day, averaged over days."""
    ok = _eligible(target.shape, mask)
    a, b = _ranks(scores, ok), _ranks(target, ok)
    m = ok.sum(-1, keepdims=True)
    a = np.where(ok, a - (m - 1) / 2, 0.0)  # eligible ranks are 0..m-1, mean (m-1)/2
    b = np.where(ok, b - (m - 1) / 2, 0.0)
    return float(((a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))).mean())


def prediction_metrics(s_hat, log_v, mask=None):
    return {"mse": mse(s_hat, log_v, mask), "nmse": nmse(s_hat, log_v, mask),
            "qlike": qlike(s_hat, log_v, mask), "rank_corr": rank_corr(s_hat, log_v, mask)}


def cutoff_metrics(s_hat, log_v, k, mask=None, band=2):
    """Bottom-k selection diagnostics (RQ2), on forecast and realized log variance.

    n_swaps         : |S* \\ S_hat|, true bottom-k stocks the model left out
    selection_error : (1/k)(sum_{S_hat \\ S*} sigma - sum_{S* \\ S_hat} sigma), which equals
                      bottom-k regret exactly when there are no true ties (P3)
    local_mse       : MSE on log variance for stocks whose true rank is within `band` of
                      the cutoff (ranks k-band+1 .. k+band, counting from 1 = least volatile)
    """
    ok = _eligible(log_v.shape, mask)
    true_rank, pred_rank = _ranks(log_v, ok), _ranks(s_hat, ok)  # 0 = least volatile
    in_true, in_pred = ok & (true_rank < k), ok & (pred_rank < k)
    missed, wrong = in_true & ~in_pred, in_pred & ~in_true
    sigma = np.exp(np.where(ok, log_v, 0.0) / 2)
    sel = ((sigma * wrong).sum(-1) - (sigma * missed).sum(-1)) / k
    near = ok & (true_rank >= k - band) & (true_rank < k + band)
    return {"n_swaps": float(missed.sum(-1).mean()),
            "selection_error": float(sel.mean()),
            "local_mse": float(((s_hat - log_v)[near] ** 2).mean())}


def backtest(weights, ret, h, cost=0.0):
    """Hold each rebalance's portfolio for h days, letting its weights drift with returns.

    weights : (K, n) target weights at K rebalance days, h trading days apart
    ret     : (K * h, n) daily simple returns; rows i*h .. i*h+h-1 are the days held after
              rebalance i. NaN (the stock has no row: it left the index) counts as zero.
    cost    : proportional cost per unit of one-way turnover, charged on rebalance days
    Returns (summary, daily net returns). In the summary, turnover is the mean of
    1/2 ||w_i - w_i^-||_1 over rebalances after the first, with w_i^- the drifted pre-trade
    weights (P4); returns and volatility are annualized with 252 days; sharpe has no
    risk-free rate; ann_return is net of `cost`.
    """
    K, n = weights.shape
    r = np.nan_to_num(ret.reshape(K, h, n))
    held = np.zeros(n)
    daily, turnover = np.empty((K, h)), np.empty(K)
    for i in range(K):
        turnover[i] = 0.5 * np.abs(weights[i] - held).sum()
        w = weights[i]
        for s in range(h):
            daily[i, s] = w @ r[i, s]
            w = w * (1 + r[i, s]) / (1 + daily[i, s])
        daily[i, 0] -= cost * turnover[i]
        held = w
    daily = daily.ravel()
    vol = daily.std(ddof=1) * np.sqrt(252) if len(daily) > 1 else np.nan
    ann = daily.mean() * 252
    return {"turnover": float(turnover[1:].mean()) if K > 1 else np.nan,
            "ann_return": float(ann), "ann_vol": float(vol),
            "sharpe": float(ann / vol) if vol > 0 else np.nan}, daily


def quintile_portfolio(scores, ret, mask=None, q=1):
    """The paper's volatility-sorted portfolio (finNN_code, financial_tests/empiricals.py):
    each day, equal weight on the eligible stocks in quintile q of the forecast (pd.qcut
    bins: q = 1 is the lowest fifth, its upper edge included), held for that day's return.

    scores : (days, n) forecasts; any monotone transform gives the same portfolios
    ret    : (days, n) simple returns over the holding day (NaN counts as zero)
    Turnover is theirs: 1/2 sum |w_t - w_{t-1}| between consecutive target weights, with
    no drift, so its level is not comparable to `backtest`'s. Returns and volatility are
    annualized with 252 days, sharpe has no risk-free rate, no costs.
    """
    ok = _eligible(scores.shape, mask) & ~np.isnan(scores)
    w = np.zeros(scores.shape)
    for t in range(len(scores)):
        s = scores[t, ok[t]]
        if len(s) < 5:
            continue
        edges = np.quantile(s, np.linspace(0, 1, 6))
        inq = (s <= edges[q]) & ((s > edges[q - 1]) if q > 1 else True)
        idx = np.flatnonzero(ok[t])[inq]
        w[t, idx] = 1.0 / len(idx)
    daily = (w * np.nan_to_num(ret)).sum(1)
    turnover = 0.5 * np.abs(np.diff(w, axis=0)).sum(1)
    vol = daily.std(ddof=1) * np.sqrt(252)
    ann = daily.mean() * 252
    return {"turnover": float(turnover.mean()), "ann_return": float(ann), "ann_vol": float(vol),
            "sharpe": float(ann / vol) if vol > 0 else np.nan, "size": float((w > 0).sum(1).mean())}
