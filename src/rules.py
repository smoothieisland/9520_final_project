"""Decision rules: forecast volatility (days x n) -> portfolio weights (days x n).

Each rule also defines its utility (the objective it maximizes, evaluated at the realized
volatility sigma) and its forecast-free baseline, as used for normalized regret in
updated_plan.tex. Both are long-only and fully invested:
  BottomK: equal weight on the k lowest forecasts (any increasing transform of volatility
           gives the same portfolio, P1); utility -sigma'w, minus the average realized
           volatility of the holdings; baseline equal weight on all eligible stocks.
  MinVar:  minimum variance with covariance diag(sigma_hat) R diag(sigma_hat) for a fixed
           correlation matrix R; utility -w' D R D w with D = diag(sigma), minus the
           portfolio variance under the realized volatilities; baseline the same rule with
           equal forecasts, which depends on R only. Invariant to rescaling sigma_hat (P2).

`mask` (bool, same shape as the forecasts) marks the stocks eligible on each day; None
means all are. Entries outside the mask are never held and may hold any value, incl. NaN.
"""

import numpy as np
import torch

import qp

K_DEFAULT = 50  # bottom 10% of the ~500 S&P 500 members (updated_plan.tex, primary k)
CHUNK = 128     # days per batched QP solve


def _eligible(shape, mask):
    return np.ones(shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)


def _equal_weight(n, mask):
    if mask is None:
        return np.full(n, 1.0 / n)
    ok = np.asarray(mask, dtype=bool)
    return ok / ok.sum(-1, keepdims=True)


class BottomK:
    name = "bottomk"

    def __init__(self, k=K_DEFAULT):
        self.k = k

    def weights(self, scores, mask=None):
        """1/k on the k lowest eligible scores; ties go to the lower asset index."""
        scores = np.asarray(scores, dtype=float)
        ok = _eligible(scores.shape, mask)
        if np.isnan(scores[ok]).any():
            raise ValueError("NaN score for an eligible stock")
        if (ok.sum(-1) < self.k).any():
            raise ValueError(f"fewer than k = {self.k} eligible stocks on some day")
        idx = np.argsort(np.where(ok, scores, np.inf), axis=-1, kind="stable")[..., :self.k]
        w = np.zeros_like(scores)
        np.put_along_axis(w, idx, 1.0 / self.k, axis=-1)
        return w

    def baseline(self, n, mask=None):
        """Equal weight on every eligible stock: (n,) without a mask, else mask-shaped."""
        return _equal_weight(n, mask)

    def utility(self, w, sigma):
        """Minus the average realized volatility of the holdings, -sigma'w."""
        return -np.where(w != 0, w * sigma, 0.0).sum(-1)


class MinVar:
    name = "minvar"

    def __init__(self, R):
        self.R = np.asarray(R, dtype=float)

    def weights(self, sigma_hat, mask=None):
        """argmin_w w' D R D w over long-only, fully invested w, D = diag(sigma_hat)."""
        s = np.asarray(sigma_hat, dtype=float)
        squeeze = s.ndim == 1
        s = np.atleast_2d(s)
        ok = _eligible(s.shape, mask).reshape(s.shape)
        if np.isnan(s[ok]).any() or (s[ok] <= 0).any():
            raise ValueError("forecast volatility must be positive for eligible stocks")
        R = torch.as_tensor(self.R)
        out = []
        with torch.no_grad():
            for i in range(0, len(s), CHUNK):
                st, al = torch.as_tensor(s[i:i + CHUNK]), torch.as_tensor(ok[i:i + CHUNK])
                out.append(qp.solve(torch.zeros_like(st), R, 0.5, scale=st, allowed=al).numpy())
        w = np.concatenate(out)
        return w[0] if squeeze else w

    def baseline(self, n, mask=None):
        """Minimum variance with equal forecasts: (n,) without a mask, else mask-shaped."""
        ones = np.ones((1, n)) if mask is None else np.ones(np.shape(mask))
        w = self.weights(ones, mask)
        return w[0] if mask is None else w

    def utility(self, w, sigma):
        """Minus the portfolio variance under the realized volatilities, -w' D R D w."""
        x = np.where(w != 0, w * sigma, 0.0)
        return -((x @ self.R) * x).sum(-1)


def make_rule(name, R=None, k=K_DEFAULT):
    if name == "bottomk":
        return BottomK(k)
    if name == "minvar":
        return MinVar(R)
    raise ValueError(f"unknown rule {name!r}")
