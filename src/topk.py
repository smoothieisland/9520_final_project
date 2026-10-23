"""Top-k pipeline: score model, top-k rule, expected regret, and training losses.

  scores  s_t = f_theta(x_t)            one score per asset, same MLP for every asset
  rule    w_t = equal weight on the k highest scores (ties: lowest asset index wins)
  regret  R_t = mean(mu over true top-k) - mean(mu over predicted top-k)

Losses train on realized returns r_{t+1} only; mu is used only for evaluation.
"""

import copy
import os

# On this Mac, torch's bundled libomp clashes with conda's OpenMP and multithreaded torch
# segfaults. Single-threaded is plenty for this small MLP. Must be set before importing torch.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)


# The installed torch (2.2) was built against numpy 1.x, so torch.from_numpy and
# Tensor.numpy() fail under numpy 2.x. Convert through Python lists instead.
def to_torch(a):
    return torch.tensor(np.asarray(a, dtype=np.float32).tolist(), dtype=torch.float32)


def to_numpy(t):
    return np.array(t.detach().tolist(), dtype=np.float64)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Maps each asset's features (..., n, p) to one score (..., n)."""

    def __init__(self, p, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(p, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Top-k rule and evaluation (numpy, arrays of shape (months, n))
# ---------------------------------------------------------------------------

def topk_indices(scores, k):
    """Indices of the k highest scores per month. Stable sort on -score, so among equal
    scores the lowest asset index comes first."""
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k]


def topk_weights(scores, k):
    """Equal weight 1/k on the top-k assets, 0 elsewhere."""
    w = np.zeros_like(scores, dtype=np.float64)
    np.put_along_axis(w, topk_indices(scores, k), 1.0 / k, axis=-1)
    return w


def topk_regret(scores, mu, k):
    """Per-month expected regret: true top-k (by mu) minus predicted top-k, both valued at mu."""
    best = (topk_weights(mu, k) * mu).sum(axis=-1)
    chosen = (topk_weights(scores, k) * mu).sum(axis=-1)
    return best - chosen


def rank_corr(scores, mu):
    """Mean over months of the Spearman correlation between scores and mu.
    Months where the scores are constant count as 0."""
    def ranks(a):
        return np.argsort(np.argsort(a, axis=-1, kind="stable"), axis=-1).astype(np.float64)

    a, b = ranks(scores), ranks(mu)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    const = np.ptp(scores, axis=-1) == 0
    denom = np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))
    rho = np.where(const, 0.0, (a * b).sum(-1) / np.where(const, 1.0, denom))
    return float(rho.mean())


# ---------------------------------------------------------------------------
# Losses (torch, tensors of shape (months, n)); each returns the mean over months
# ---------------------------------------------------------------------------

def mse_loss(scores, r):
    return ((scores - r) ** 2).mean()


def listmle_loss(scores, r, k):
    """Top-k ListMLE. pi orders assets by realized return (descending), and

        l(s, pi) = -sum_{t=1}^{k} [ s_{pi(t)} - logsumexp(s_{pi(t)}, ..., s_{pi(n)}) ]
    """
    pi = torch.argsort(r, dim=-1, descending=True, stable=True)
    s = torch.gather(scores, -1, pi)                               # scores in pi order
    tail_lse = torch.logcumsumexp(s.flip(-1), dim=-1).flip(-1)     # logsumexp of s[t:]
    return -(s[:, :k] - tail_lse[:, :k]).sum(-1).mean()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(loss_fn, x_tr, r_tr, x_va, r_va, seed, lr=1e-3, weight_decay=0.0,
          hidden=32, batch_months=32, max_epochs=200, patience=20):
    """Adam on minibatches of months; keep the weights with the lowest validation loss
    (early stopping). Inputs are torch tensors. Returns (model, best validation loss)."""
    torch.manual_seed(seed)
    model = MLP(x_tr.shape[-1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(batch_months):
            opt.zero_grad()
            loss_fn(model(x_tr[idx]), r_tr[idx]).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(x_va), r_va))
        if val < best_val:
            best_val, best_state, bad_epochs = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val
