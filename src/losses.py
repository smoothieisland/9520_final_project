"""Training losses (torch) for volatility forecasts.

s_hat, log_v: (days, n) predicted and realized log variance (annualized, natural log), so
sigma = exp(log_v / 2) is realized annualized volatility. All losses train on realized
log_v only (updated_plan.tex). `mask` (bool, same shape) marks the eligible stocks on each
day; None means all are. log_v may be NaN outside the mask, but s_hat must be finite
everywhere: fill the features of ineligible stocks before the forward pass, since NaN
inputs would turn the parameter gradients into NaN even where the loss ignores them.

MSE and SPO+ are not invariant to a common shift of a day's s_hat, and need not be: the
level of volatility is persistent and predictable, and it is what the paper's MSE is
scored on; QLIKE likewise. Both decision rules, ListMLE, the pairwise loss, and QP regret
ignore it (P1, P2).
"""

import torch

import qp


def _mask(x, mask):
    return torch.ones_like(x, dtype=torch.bool) if mask is None else mask


def mse(s_hat, log_v, mask=None):
    """MSE on log variance, pooled over eligible stocks and days (the paper's objective).

    The paper standardizes log variance with training statistics before taking the MSE;
    that only multiplies this loss by a constant.
    """
    m = _mask(s_hat, mask)
    return torch.where(m, s_hat - log_v, 0.0).pow(2).sum() / m.sum()


def qlike(s_hat, log_v, mask=None):
    """QLIKE loss of variance forecast exp(s_hat) for realized variance exp(log_v):
    v / v_hat - log(v / v_hat) - 1, pooled over eligible stocks and days.

    Robust to noise in the variance proxy (Patton 2011); its minimizer is log E[v | x],
    while MSE on log variance targets E[log v | x]. It needs the level of log variance, so
    s_hat and log_v are in raw (not standardized) units.
    """
    m = _mask(s_hat, mask)
    d = torch.where(m, log_v - s_hat, 0.0)
    return torch.where(m, torch.exp(d) - d - 1, 0.0).sum() / m.sum()


def pairwise(s_hat, log_v, mask=None, temperature=1.0):
    """Pairwise logistic (RankNet) loss on each day's ordering of eligible stocks.

    For every pair with log_v_i < log_v_j, the forecast should also have s_hat_i < s_hat_j:
      log(1 + exp((s_hat_i - s_hat_j) / temperature)),
    averaged over the day's pairs and then over days, so days with more eligible stocks do
    not count more. Ties in log_v are skipped. Loops over days to keep memory at one day's
    n x n pair matrix.
    """
    m = _mask(s_hat, mask)
    out = []
    for d in range(s_hat.shape[0]):
        s, y = s_hat[d, m[d]], log_v[d, m[d]]
        lower = y[:, None] < y[None, :]  # i ranks below j in realized variance
        z = (s[:, None] - s[None, :]) / temperature
        out.append(torch.nn.functional.softplus(z)[lower].mean())
    return torch.stack(out).mean()


def listmle(s_hat, log_v, k=None, mask=None, temperature=1.0):
    """Top-k ListMLE (Plackett-Luce) for the k lowest volatilities.

    pi orders eligible stocks by ascending realized log_v, and the Plackett-Luce scores are
    s = -s_hat / temperature, so low forecast volatility means a high score:
      -sum_{t=1..k} [ s_pi(t) - log sum_{u>=t} exp(s_pi(u)) ]   (u over eligible stocks).
    Ineligible stocks are sorted last and get a score far below every eligible one, so
    they contribute nothing. k = None uses each day's full eligible list.
    """
    m = _mask(s_hat, mask)
    if k is not None and (m.sum(-1) < k).any():
        raise ValueError(f"fewer than k = {k} eligible stocks on some day")
    order = log_v.masked_fill(~m, float("inf")).argsort(dim=-1)
    s = (-s_hat / temperature).masked_fill(~m, -1e30).gather(-1, order)
    tail = s.flip(-1).logcumsumexp(-1).flip(-1)  # log sum_{u >= t} exp(s_u)
    keep = m.gather(-1, order)  # eligible stocks come first
    if k is not None:
        keep = keep & (torch.arange(s.shape[-1], device=s.device) < k)
    return torch.where(keep, tail - s, 0.0).sum(-1).mean()


def bottomk_weights(scores, k, mask=None):
    """Equal-weight portfolio of the k lowest eligible scores (no gradient)."""
    m = _mask(scores, mask)
    if (m.sum(-1) < k).any():
        raise ValueError(f"fewer than k = {k} eligible stocks on some day")
    idx = scores.masked_fill(~m, float("inf")).topk(k, dim=-1, largest=False).indices
    return torch.zeros_like(scores).scatter(-1, idx, 1.0 / k)


def spo_plus_bottomk(s_hat, log_v, k, mask=None):
    """SPO+ for equal-weight bottom-k, with cost c = sigma and prediction c_hat = sigma_hat.

    For a minimization problem over W_k = {0 <= w <= 1/k, 1'w = 1},
      SPO+ = max_w (c - 2 c_hat)'w + 2 c_hat'w_c - c'w_c = u'(w_c - w_u),
    with u = 2 c_hat - c, w_u = bottom-k of u, and w_c = bottom-k of c (the oracle). As the
    frozen-winner line u'(w_c - w_u) its value is SPO+ and its gradient in c_hat is the
    subgradient 2(w_c - w_u) (Elmachtoub & Grigas, Prop. 3).
    """
    m = _mask(s_hat, mask)
    c_hat = torch.exp(s_hat / 2)
    c = torch.exp(log_v / 2)
    u = 2 * c_hat - c
    w_u = bottomk_weights(u.detach(), k, m)
    w_c = bottomk_weights(c, k, m)
    return torch.where(m, u, 0.0).mul(w_c - w_u).sum(-1).mean()


def minvar_regret(s_hat, log_v, R, mask=None):
    """Realized portfolio variance w' D R D w of the minimum-variance portfolio for
    sigma_hat = exp(s_hat / 2), with D = diag(sigma), differentiated through the QP.

    Equals realized regret C(w(sigma_hat); sigma) - C(w(sigma); sigma) up to a term
    independent of s_hat, so it has the same gradient and minimizer. Like the rule, it is
    invariant to adding a constant to a day's s_hat (P2).
    """
    m = _mask(s_hat, mask)
    w = qp.solve(torch.zeros_like(s_hat), R, 0.5, scale=torch.exp(s_hat / 2), allowed=m)
    # zero out NaN targets first: where() alone would still send 0 * NaN back to w
    x = w * torch.exp(torch.where(m, log_v, 0.0) / 2)
    return ((x @ R) * x).sum(-1).mean()


def turnover_penalty(s_hat, mask=None, eps=1e-8):
    """Mean squared day-over-day change in each stock's standardized cross-sectional position.

    z_{i,t} = (s_{i,t} - mean_t) / std_t over the stocks eligible on day t, so a common
    shift or rescaling of a day's forecasts, which leaves every bottom-k portfolio
    unchanged, leaves the penalty unchanged too. Pairs are consecutive rows of s_hat (the
    caller passes consecutive days) and stocks eligible on both days.
    """
    m = _mask(s_hat, mask)
    w = m.to(s_hat.dtype)
    n = w.sum(-1, keepdim=True).clamp_min(1)
    mu = (s_hat * w).sum(-1, keepdim=True) / n
    var = ((s_hat - mu) * w).pow(2).sum(-1, keepdim=True) / n
    z = (s_hat - mu) / (var + eps).sqrt()
    both = m[1:] & m[:-1]
    d = torch.where(both, z[1:] - z[:-1], 0.0)
    return d.pow(2).sum() / both.sum().clamp_min(1)


def make_loss(name, rule, temperature=1.0):
    """Loss function (s_hat, log_v, mask=None) -> scalar for a loss name and decision rule.

    "dfl" is the rule's decision-focused loss: SPO+ for bottom-k, QP regret for minimum
    variance. MSE and QLIKE ignore the rule. ListMLE is truncated at the rule's k for bottom-k and uses each day's full
    eligible list for minimum variance.
    """
    if name == "mse":
        return mse
    if name == "qlike":
        return qlike
    if name == "pairwise":
        return lambda s_hat, log_v, mask=None: pairwise(s_hat, log_v, mask, temperature)
    if rule.name not in ("bottomk", "minvar"):
        raise ValueError(f"unknown rule {rule.name!r}")
    if name == "listmle":
        k = rule.k if rule.name == "bottomk" else None
        return lambda s_hat, log_v, mask=None: listmle(s_hat, log_v, k, mask, temperature)
    if name == "dfl" and rule.name == "bottomk":
        return lambda s_hat, log_v, mask=None: spo_plus_bottomk(s_hat, log_v, rule.k, mask)
    if name == "dfl" and rule.name == "minvar":
        R = torch.as_tensor(rule.R)
        return lambda s_hat, log_v, mask=None: minvar_regret(s_hat, log_v, R, mask)
    raise ValueError(f"unknown loss {name!r} for rule {rule.name!r}")
