"""Decision rules: scores (months x n) -> portfolio weights (months x n).

Each rule also defines its utility (the objective it maximizes, evaluated at some returns)
and its forecast-free baseline, as used for normalized regret in plan.tex:
  TopK: equal weight on the k highest scores; utility mu'w; baseline equal weight on all.
  MVO:  long-only mean-variance; utility mu'w - lam w'Sigma w; baseline minimum variance
        (MVO with constant scores).
"""

import numpy as np
import torch

import qp

K_DEFAULT = 5       # top 20% of the 25 portfolios
LAM_DEFAULT = 10.0  # oracle holds 2-4 assets at mid SNR; see README "Choice of lambda"


class TopK:
    name = "topk"

    def __init__(self, k=K_DEFAULT):
        self.k = k

    def weights(self, scores):
        """1/k on the k highest scores; ties go to the lower asset index."""
        scores = np.asarray(scores)
        idx = np.argsort(-scores, axis=-1, kind="stable")[..., :self.k]
        w = np.zeros_like(scores, dtype=float)
        np.put_along_axis(w, idx, 1.0 / self.k, axis=-1)
        return w

    def baseline(self, n):
        return np.full(n, 1.0 / n)

    def utility(self, w, returns):
        return (w * returns).sum(-1)


class MVO:
    name = "mvo"

    def __init__(self, Sigma, lam=LAM_DEFAULT):
        self.Sigma = np.asarray(Sigma, dtype=float)
        self.lam = lam

    def weights(self, scores):
        with torch.no_grad():
            w = qp.solve(torch.as_tensor(np.asarray(scores, dtype=float)), self.Sigma, self.lam)
        return w.numpy()

    def baseline(self, n):
        return self.weights(np.zeros((1, n)))[0]

    def utility(self, w, returns):
        return (w * returns).sum(-1) - self.lam * np.einsum("...i,ij,...j->...", w, self.Sigma, w)


def make_rule(name, Sigma=None, k=K_DEFAULT, lam=LAM_DEFAULT):
    if name == "topk":
        return TopK(k)
    if name == "mvo":
        return MVO(Sigma, lam)
    raise ValueError(f"unknown rule {name!r}")
