"""Training losses (torch). mu_hat, r: (months, n) scores and realized returns.

All losses train on realized returns only (plan.tex). Every loss here is invariant to
adding a constant to all of a month's scores, so none of them has to learn the common
level or the month's common shock.
"""

import torch

import qp


def center(v):
    return v - v.mean(-1, keepdim=True)


def mse(mu_hat, r):
    """MSE on cross-sectionally demeaned scores and returns.

    Demeaning removes each month's common shock from the target, which otherwise adds
    noise (about 6x the cross-sectional variance on FF25) that no per-asset feature
    explains; the other losses are shift-invariant and never see it.
    """
    return ((center(mu_hat) - center(r)) ** 2).mean()


def listmle(mu_hat, r, k, temperature=1.0):
    """Top-k ListMLE (Plackett-Luce), with pi = assets ordered by realized return.

    -sum_{t=1..k} [ s_pi(t) - log sum_{u>=t} exp(s_pi(u)) ],  s = mu_hat / temperature.
    The scale of ListMLE scores is arbitrary; `temperature` only fixes the units the
    softmax works in (we use the return scale the model's outputs are expressed in).
    """
    order = r.argsort(dim=-1, descending=True)
    s = (mu_hat / temperature).gather(-1, order)
    tail = s.flip(-1).logcumsumexp(-1).flip(-1)  # log sum_{u >= t} exp(s_u)
    return (tail - s)[..., :k].sum(-1).mean()


def topk_weights(scores, k):
    """Equal-weight top-k portfolio (no gradient)."""
    idx = scores.topk(k, dim=-1).indices
    return torch.zeros_like(scores).scatter(-1, idx, 1.0 / k)


def spo_plus_topk(mu_hat, r, k):
    """SPO+ for equal-weight top-k, in return form.

    SPO+ = max_w v'w - v'w_r with v = 2 mu_hat - r; equivalently the frozen-winner line
    v'(w_v - w_r), whose value is SPO+ and whose gradient is the subgradient
    2(w_v - w_r) (Elmachtoub & Grigas, Prop. 3).
    """
    v = 2 * mu_hat - r
    w_v = topk_weights(v.detach(), k)
    w_r = topk_weights(r, k)
    return (v * (w_v - w_r)).sum(-1).mean()


def qp_regret(mu_hat, r, Sigma, lam):
    """Negative realized MVO utility of w*(mu_hat), differentiated through the QP.

    Equals realized regret U(w*(r); r) - U(w*(mu_hat); r) up to a term independent of
    mu_hat, so it has the same gradient and minimizer.
    """
    w = qp.solve(mu_hat, Sigma, lam)
    return (-(r * w).sum(-1) + lam * ((w @ Sigma) * w).sum(-1)).mean()


def make_loss(name, rule, n, temperature=1.0):
    """Loss function (mu_hat, r) -> scalar for a loss name and decision rule.

    "dfl" is the rule's decision-focused loss: SPO+ for top-k, QP regret for MVO.
    ListMLE is truncated at the rule's k for top-k and uses the full list for MVO.
    """
    if name == "mse":
        return mse
    if name == "listmle":
        k = rule.k if rule.name == "topk" else n
        return lambda mu_hat, r: listmle(mu_hat, r, k, temperature)
    if name == "dfl" and rule.name == "topk":
        return lambda mu_hat, r: spo_plus_topk(mu_hat, r, rule.k)
    if name == "dfl" and rule.name == "mvo":
        Sigma = torch.as_tensor(rule.Sigma)
        return lambda mu_hat, r: qp_regret(mu_hat, r, Sigma, rule.lam)
    raise ValueError(f"unknown loss {name!r} for rule {rule.name!r}")
