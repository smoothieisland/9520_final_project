import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import qp  # noqa: E402

# FF25 excess-return sample covariance, 1963-07 to 1994-12: a realistic 25-asset Sigma.
SIGMA = np.cov(data.load_fama_french(end="1994-12")["excess"].to_numpy(), rowvar=False)
N = 25
LAM = 10.0


def random_mu(months, scale=0.003, seed=0):
    return torch.tensor(scale * np.random.default_rng(seed).standard_normal((months, N)))


def cvxpy_mvo(mu, lam=LAM):
    x = cp.Variable(N)
    cp.Problem(cp.Maximize(mu @ x - lam * cp.quad_form(x, cp.psd_wrap(SIGMA))),
               [x >= 0, cp.sum(x) == 1]).solve(solver=cp.CLARABEL)
    return x.value


def utility(mu, w, lam=LAM):
    return mu @ w - lam * w @ SIGMA @ w


def test_matches_cvxpy_and_is_at_least_as_good():
    for scale in (0.0, 0.001, 0.003, 0.01):
        mu = random_mu(20, scale, seed=1)
        w = qp.solve(mu, SIGMA, LAM).numpy()
        for i in range(20):
            ref = cvxpy_mvo(mu[i].numpy())
            np.testing.assert_allclose(w[i], ref, atol=1e-3)
            assert utility(mu[i].numpy(), w[i]) >= utility(mu[i].numpy(), ref) - 1e-12


def test_feasible_and_kkt():
    mu = random_mu(2000, seed=2)
    w = qp.solve(mu, SIGMA, LAM)
    assert (w >= 0).all()
    np.testing.assert_allclose(w.sum(-1).numpy(), 1, atol=1e-12)
    g = (mu - 2 * LAM * w @ torch.tensor(SIGMA)).numpy()
    held = (w > 0).numpy()
    for i in range(len(g)):
        nu = g[i][held[i]].mean()
        assert np.ptp(g[i][held[i]]) < 1e-12           # equal marginal utility on held
        assert (g[i][~held[i]] <= nu + 1e-12).all()    # no unheld asset is better


def test_shift_invariant_and_scale_is_risk_aversion():
    mu = random_mu(200, seed=3)
    w = qp.solve(mu, SIGMA, LAM)
    torch.testing.assert_close(qp.solve(mu + 0.05, SIGMA, LAM), w, atol=1e-10, rtol=0)
    # P2: scaling scores by a is the same as replacing lam by lam / a
    for a in (0.5, 2.0):
        torch.testing.assert_close(qp.solve(a * mu, SIGMA, LAM), qp.solve(mu, SIGMA, LAM / a),
                                   atol=1e-10, rtol=0)


def jacobian(mu_row):
    return torch.autograd.functional.jacobian(lambda m: qp.solve(m, SIGMA, LAM), mu_row)[0, :, 0, :]


def test_gradient_matches_finite_differences_and_closed_form():
    for seed in range(5):
        mu = random_mu(1, seed=10 + seed)
        J = jacobian(mu)
        eps = 1e-7
        J_fd = torch.zeros(N, N, dtype=torch.float64)
        for i in range(N):
            e = torch.zeros(1, N, dtype=torch.float64)
            e[0, i] = eps
            J_fd[:, i] = ((qp.solve(mu + e, SIGMA, LAM) - qp.solve(mu - e, SIGMA, LAM)) / (2 * eps))[0]
        assert (J - J_fd).abs().max() < 1e-6 * max(1.0, J.abs().max())

        held = (qp.solve(mu, SIGMA, LAM)[0] > 0).nonzero().flatten()
        S_inv = torch.linalg.inv(torch.tensor(SIGMA)[held][:, held])
        one = torch.ones(len(held), 1, dtype=torch.float64)
        P = S_inv - S_inv @ one @ one.T @ S_inv / (one.T @ S_inv @ one)
        torch.testing.assert_close(J[held][:, held], P / (2 * LAM), atol=1e-10, rtol=1e-10)
        assert J[:, [i for i in range(N) if i not in held]].abs().max() == 0


def test_zero_gradient_at_single_asset_corner():
    mu = torch.zeros(1, N, dtype=torch.float64)
    mu[0, 7] = 0.5  # so attractive that MVO is all-in on asset 7
    w = qp.solve(mu, SIGMA, LAM)
    assert w[0, 7] == 1
    assert jacobian(mu).abs().max() == 0


def test_gradient_matches_cvxpylayers():
    from cvxpylayers.torch import CvxpyLayer

    m = cp.Parameter(N)
    x = cp.Variable(N)
    prob = cp.Problem(cp.Maximize(m @ x - LAM * cp.quad_form(x, cp.psd_wrap(SIGMA))),
                      [x >= 0, cp.sum(x) == 1])
    layer = CvxpyLayer(prob, parameters=[m], variables=[x])
    r = torch.tensor(np.random.default_rng(5).standard_normal(N) * 0.05)
    for seed in range(3):
        mu = random_mu(1, seed=20 + seed)[0].requires_grad_()
        (w_ref,) = layer(mu, solver_args={"eps": 1e-10, "max_iters": 100_000})
        (g_ref,) = torch.autograd.grad((r * w_ref).sum(), mu)
        mu2 = mu.detach().clone().requires_grad_()
        (g,) = torch.autograd.grad((r * qp.solve(mu2.unsqueeze(0), SIGMA, LAM)[0]).sum(), mu2)
        assert (g - g_ref).abs().max() < 1e-3 * max(1.0, g.abs().max())


# ---------------------------------------------------------------------------
# Per-row scale and allowed sets (minimum variance with forecast volatilities)
# ---------------------------------------------------------------------------

def _corr():
    d = np.sqrt(np.diag(SIGMA))
    return torch.tensor(SIGMA / d[:, None] / d[None, :])


def test_scale_matches_explicit_row_covariance():
    R = _corr()
    scale = torch.tensor(np.exp(0.4 * np.random.default_rng(10).standard_normal((4, N))))
    mu = random_mu(4, seed=11)
    w = qp.solve(mu, R, LAM, scale=scale)
    for i in range(4):
        S_i = scale[i, :, None] * R * scale[i, None, :]
        torch.testing.assert_close(w[i], qp.solve(mu[i:i + 1], S_i, LAM)[0], atol=1e-10, rtol=0)


def test_allowed_restricts_to_subproblem():
    R = _corr()
    rng = np.random.default_rng(12)
    scale = torch.tensor(np.exp(0.4 * rng.standard_normal((3, N))))
    allowed = torch.tensor(rng.random((3, N)) < 0.6)
    scale_nan = scale.masked_fill(~allowed, float("nan"))  # ignored where not allowed
    w = qp.solve(torch.zeros(3, N, dtype=torch.float64), R, 0.5, scale=scale_nan, allowed=allowed)
    assert (w[~allowed] == 0).all() and torch.isfinite(w).all()
    for i in range(3):
        a = allowed[i]
        sub = qp.solve(torch.zeros(1, int(a.sum()), dtype=torch.float64), R[a][:, a], 0.5,
                       scale=scale[i:i + 1, a])
        torch.testing.assert_close(w[i, a], sub[0], atol=1e-10, rtol=0)


def test_gradient_in_scale_matches_finite_differences():
    R = _corr()
    scale = torch.tensor(np.exp(0.3 * np.random.default_rng(13).standard_normal((2, N))))
    r = torch.tensor(np.random.default_rng(14).standard_normal((2, N)))
    f = lambda s: (qp.solve(torch.zeros_like(s), R, 0.5, scale=s) * r).sum()  # noqa: E731
    s = scale.clone().requires_grad_()
    (g,) = torch.autograd.grad(f(s), s)
    fd = torch.zeros_like(scale)
    for idx in np.ndindex(*scale.shape):
        e = torch.zeros_like(scale)
        e[idx] = 1e-7
        fd[idx] = (f(scale + e) - f(scale - e)) / 2e-7
    torch.testing.assert_close(g, fd, atol=1e-5, rtol=1e-4)
