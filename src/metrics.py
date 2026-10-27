"""Evaluation metrics. Inputs are arrays (months x n); outputs are averages over months.

Decision metrics follow plan.tex: both the model's and the oracle's portfolios are scored
with the true mu, so regret measures decision quality net of realized noise. Values are in
decimal monthly returns (multiply by 1e4 for basis points).
"""

import numpy as np

from synthetic import center


def decision_metrics(rule, scores, mu):
    """Expected regret of acting on `scores` instead of the true `mu`.

    regret      = U(w(mu); mu) - U(w(scores); mu), averaged over months
    oracle_edge = U(w(mu); mu) - U(baseline; mu), the most any forecast can add
    norm_regret = regret / oracle_edge (ratio of averages); 0 = oracle, 1 = no forecast
    """
    u_model = rule.utility(rule.weights(scores), mu)
    u_oracle = rule.utility(rule.weights(mu), mu)
    u_base = rule.utility(rule.baseline(mu.shape[-1]), mu)
    regret = (u_oracle - u_model).mean()
    edge = (u_oracle - u_base).mean()
    return {"regret": float(regret), "oracle_edge": float(edge),
            "norm_regret": float(regret / edge), "utility": float(u_model.mean())}


def realized_utility(rule, scores, r):
    """Average utility of the rule's portfolios at realized returns (usable on validation)."""
    return float(rule.utility(rule.weights(scores), r).mean())


def cs_mse(scores, mu):
    """MSE after removing each month's cross-asset average from both (shift-invariant)."""
    return float(((center(scores) - center(mu)) ** 2).mean())


def _ranks(a):
    return np.argsort(np.argsort(a, axis=-1), axis=-1).astype(float)


def rank_corr(scores, mu):
    """Spearman correlation across assets, per month, averaged over months."""
    a, b = center(_ranks(scores)), center(_ranks(mu))
    return float(((a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))).mean())


def prediction_metrics(scores, mu):
    return {"cs_mse": cs_mse(scores, mu), "rank_corr": rank_corr(scores, mu)}


def cutoff_metrics(scores, mu, k, band=2):
    """Top-k selection diagnostics (RQ2).

    n_swaps         : |S* \\ S_hat|, true top-k assets the model left out
    selection_error : (1/k)(sum_{S* \\ S_hat} mu - sum_{S_hat \\ S*} mu), which equals
                      top-k regret exactly when there are no true ties (P3)
    local_cs_mse    : cs-MSE on assets whose true rank is within `band` of the cutoff
                      (ranks k-band+1 .. k+band, counting from 1 = best)
    """
    true_rank = np.argsort(np.argsort(-mu, axis=-1), axis=-1)  # 0 = best
    pred_rank = np.argsort(np.argsort(-scores, axis=-1, kind="stable"), axis=-1)
    in_true, in_pred = true_rank < k, pred_rank < k
    missed, wrong = in_true & ~in_pred, in_pred & ~in_true
    sel = ((mu * missed).sum(-1) - (mu * wrong).sum(-1)) / k
    near = (true_rank >= k - band) & (true_rank < k + band)
    err2 = (center(scores) - center(mu)) ** 2
    return {"n_swaps": float(missed.sum(-1).mean()),
            "selection_error": float(sel.mean()),
            "local_cs_mse": float(err2[near].mean())}
