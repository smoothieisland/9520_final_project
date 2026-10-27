"""Long-only mean-variance optimization, batched over months, in torch.

    w*(mu) = argmax_{w >= 0, 1'w = 1}  mu'w - lam w' Sigma w

solve() runs a primal active-set method on all months at once: start from the best single
asset, then repeatedly solve the problem restricted to the held set exactly (its KKT
system), stepping back to feasibility and dropping an asset when a weight would turn
negative, or adding the asset that most violates optimality. Long-only MVO on FF25 holds
only a few assets, so this takes a handful of batched linear solves.

The final solve on the optimal held set is a linear solve in mu, so autograd
differentiates it: the returned weights carry dw_A/dmu_A = P / (2 lam),
P = S^-1 - S^-1 1 1' S^-1 / (1' S^-1 1) with S = Sigma_AA, and zero for assets not held.
This is the derivative of the true solution map wherever the held set is locally
constant (no weight exactly at 0).
"""

import torch


def _kkt_solve(mu, Sigma, lam, active):
    """Exact solution of the problem restricted to `active` (equality constraint only).

    Rows for held assets:  2 lam (Sigma w)_i + nu = mu_i
    Rows for other assets: w_i = 0
    Last row:              sum of held weights = 1
    Returns (w, nu); differentiable in mu.

    Only held assets enter the system: each row's held assets are gathered to the front
    and padded to the batch's largest held count m, so the solve is (m+1) x (m+1) rather
    than (n+1) x (n+1) -- about 10x faster, since long-only MVO holds few assets.
    """
    m = int(active.sum(-1).max())
    idx = torch.argsort((~active).to(torch.int8), dim=-1, stable=True)[:, :m]  # held first
    a = active.gather(-1, idx).to(mu.dtype)  # 1 for held, 0 for padding
    S = Sigma[idx.unsqueeze(-1), idx.unsqueeze(-2)]
    K = 2 * lam * S * a.unsqueeze(-1) * a.unsqueeze(-2) + torch.diag_embed(1 - a)
    top = torch.cat([K, a.unsqueeze(-1)], dim=-1)
    bottom = torch.cat([a, torch.zeros_like(a[..., :1])], dim=-1).unsqueeze(-2)
    A = torch.cat([top, bottom], dim=-2)
    rhs = torch.cat([mu.gather(-1, idx) * a, torch.ones_like(mu[..., :1])], dim=-1)
    sol = torch.linalg.solve(A, rhs)
    w = torch.zeros_like(mu).scatter(-1, idx, sol[..., :m] * a)
    return w, sol[..., m]


def dual_slack(w, nu, mu, Sigma, lam):
    """mu_j - 2 lam (Sigma w)_j - nu: zero on held assets, must be <= 0 on the others."""
    return mu - 2 * lam * w @ Sigma - nu.unsqueeze(-1)


def _active_set(mu, Sigma, lam, tol, max_iter):
    """Optimal held set for each row (no gradient)."""
    rows = torch.arange(mu.shape[0])
    start = (mu - lam * torch.diagonal(Sigma)).argmax(-1)  # best single asset
    active = torch.zeros_like(mu, dtype=torch.bool)
    active[rows, start] = True
    w = active.to(mu.dtype)
    done = torch.zeros(mu.shape[0], dtype=torch.bool)
    for _ in range(max_iter):
        w_eq, nu = _kkt_solve(mu, Sigma, lam, active)
        blocking = active & (w_eq < 0)
        step = blocking.any(-1) & ~done

        # Rows where the restricted solution is infeasible: move toward it until the
        # first weight hits zero, and drop that asset.
        ratio = torch.where(blocking, w / (w - w_eq), torch.full_like(w, torch.inf))
        alpha, drop = ratio.min(-1)
        w_step = w + alpha.unsqueeze(-1) * (w_eq - w)
        w_step[rows, drop] = 0
        w = torch.where(step.unsqueeze(-1), w_step.clamp_min(0), w)
        active[rows[step], drop[step]] = False

        # Rows where it is feasible: accept it, then add the most violating asset if any.
        settle = ~blocking.any(-1) & ~done
        w = torch.where(settle.unsqueeze(-1), w_eq.clamp_min(0), w)
        slack = torch.where(active, -torch.inf, dual_slack(w_eq, nu, mu, Sigma, lam))
        worst, add = slack.max(-1)
        grow = settle & (worst > tol)
        active[rows[grow], add[grow]] = True
        done |= settle & ~grow
        if done.all():
            return active
    raise RuntimeError(f"MVO active-set method did not converge for {int((~done).sum())} rows")


def solve(mu, Sigma, lam, tol=1e-12, max_iter=None):
    """MVO weights for each row of mu (months x n); differentiable in mu."""
    Sigma = torch.as_tensor(Sigma, dtype=mu.dtype)
    flat = mu.reshape(-1, mu.shape[-1])
    with torch.no_grad():
        active = _active_set(flat.detach(), Sigma, lam, tol, max_iter or 4 * mu.shape[-1])
    w, _ = _kkt_solve(flat, Sigma, lam, active)
    return w.reshape(mu.shape)
