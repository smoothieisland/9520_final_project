"""Long-only mean-variance optimization, batched over rows (days or months), in torch.

    w*(mu) = argmax_{w >= 0, 1'w = 1, w_i = 0 unless allowed_i}  mu'w - lam w' Sigma_row w,
    Sigma_row = diag(d) Sigma diag(d)

with a per-row scale d (default 1, i.e. Sigma_row = Sigma). Minimum variance with
forecast volatilities is mu = 0, Sigma = R (a correlation matrix), d = sigma_hat.

solve() runs a primal active-set method on all rows at once: start from the best single
asset, then repeatedly solve the problem restricted to the held set exactly (its KKT
system), stepping back to feasibility and dropping an asset when a weight would turn
negative, or adding the asset that most violates optimality. Long-only portfolios hold
few assets, so this takes a modest number of batched linear solves.

The final solve on the optimal held set is differentiable in mu and d, so autograd
differentiates it: with d = 1 the returned weights carry dw_A/dmu_A = P / (2 lam),
P = S^-1 - S^-1 1 1' S^-1 / (1' S^-1 1) with S = Sigma_AA, and zero for assets not held.
This is the derivative of the true solution map wherever the held set is locally
constant (no weight exactly at 0).
"""

import torch


def _row_cov(Sigma, scale, idx):
    """Sigma_row restricted to the gathered assets idx (rows x m x m)."""
    S = Sigma[idx.unsqueeze(-1), idx.unsqueeze(-2)]
    if scale is None:
        return S
    d = scale.gather(-1, idx)
    return S * d.unsqueeze(-1) * d.unsqueeze(-2)


def _kkt_solve(mu, Sigma, lam, active, scale=None):
    """Exact solution of the problem restricted to `active` (equality constraint only).

    Rows for held assets:  2 lam (Sigma_row w)_i + nu = mu_i
    Rows for other assets: w_i = 0
    Last row:              sum of held weights = 1
    Returns (w, nu); differentiable in mu and scale.

    Only held assets enter the system: each row's held assets are gathered to the front
    and padded to the batch's largest held count m, so the solve is (m+1) x (m+1) rather
    than (n+1) x (n+1) -- about 10x faster, since long-only portfolios hold few assets.
    """
    m = int(active.sum(-1).max())
    idx = torch.argsort((~active).to(torch.int8), dim=-1, stable=True)[:, :m]  # held first
    a = active.gather(-1, idx).to(mu.dtype)  # 1 for held, 0 for padding
    S = _row_cov(Sigma, scale, idx)
    K = 2 * lam * S * a.unsqueeze(-1) * a.unsqueeze(-2) + torch.diag_embed(1 - a)
    top = torch.cat([K, a.unsqueeze(-1)], dim=-1)
    bottom = torch.cat([a, torch.zeros_like(a[..., :1])], dim=-1).unsqueeze(-2)
    A = torch.cat([top, bottom], dim=-2)
    rhs = torch.cat([mu.gather(-1, idx) * a, torch.ones_like(mu[..., :1])], dim=-1)
    sol = torch.linalg.solve(A, rhs)
    w = torch.zeros_like(mu).scatter(-1, idx, sol[..., :m] * a)
    return w, sol[..., m]


def dual_slack(w, nu, mu, Sigma, lam, scale=None):
    """mu_j - 2 lam (Sigma_row w)_j - nu: zero on held assets, must be <= 0 on the others."""
    Sw = w @ Sigma if scale is None else ((w * scale) @ Sigma) * scale
    return mu - 2 * lam * Sw - nu.unsqueeze(-1)


def _active_set(mu, Sigma, lam, tol, max_iter, scale=None, allowed=None):
    """Optimal held set for each row (no gradient)."""
    rows = torch.arange(mu.shape[0])
    var = torch.diagonal(Sigma) if scale is None else torch.diagonal(Sigma) * scale ** 2
    single = mu - lam * var
    if allowed is not None:
        single = single.masked_fill(~allowed, -torch.inf)
    start = single.argmax(-1)  # best single asset
    active = torch.zeros_like(mu, dtype=torch.bool)
    active[rows, start] = True
    w = active.to(mu.dtype)
    done = torch.zeros(mu.shape[0], dtype=torch.bool)
    for _ in range(max_iter):
        w_eq, nu = _kkt_solve(mu, Sigma, lam, active, scale)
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
        closed = active if allowed is None else active | ~allowed
        slack = torch.where(closed, -torch.inf, dual_slack(w_eq, nu, mu, Sigma, lam, scale))
        worst, add = slack.max(-1)
        grow = settle & (worst > tol)
        active[rows[grow], add[grow]] = True
        done |= settle & ~grow
        if done.all():
            return active
    raise RuntimeError(f"active-set method did not converge for {int((~done).sum())} rows")


def solve(mu, Sigma, lam, tol=1e-12, max_iter=None, scale=None, allowed=None):
    """Long-only weights for each row of mu (rows x n); differentiable in mu and scale.

    scale (rows x n) gives Sigma_row = diag(scale) Sigma diag(scale); allowed (bool,
    rows x n) restricts each row to its allowed assets, whose scale is then ignored
    (it may be NaN).
    """
    Sigma = torch.as_tensor(Sigma, dtype=mu.dtype)
    flat = mu.reshape(-1, mu.shape[-1])
    if allowed is not None:
        allowed = allowed.reshape(flat.shape)
    if scale is not None:
        scale = scale.reshape(flat.shape)
        if allowed is not None:
            scale = torch.where(allowed, scale, torch.ones_like(scale))
    with torch.no_grad():
        active = _active_set(flat.detach(), Sigma, lam, tol, max_iter or 4 * mu.shape[-1],
                             None if scale is None else scale.detach(), allowed)
    w, _ = _kkt_solve(flat, Sigma, lam, active, scale)
    return w.reshape(mu.shape)
