import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import losses  # noqa: E402
import qp  # noqa: E402

SIGMA = torch.tensor(data.load_calibration()["Sigma"])
N = 25


def t(x):
    return torch.tensor(x, dtype=torch.float64)


def grad(f, x):
    x = x.clone().requires_grad_()
    (g,) = torch.autograd.grad(f(x), x)
    return g


def finite_diff(f, x, eps=1e-6):
    g = torch.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        e = torch.zeros_like(x)
        e[idx] = eps
        g[idx] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def random_case(months=4, seed=0):
    rng = np.random.default_rng(seed)
    return t(0.01 * rng.standard_normal((months, N))), t(0.05 * rng.standard_normal((months, N)))


def test_spo_plus_case_a():
    mu_hat, r = t([[1.0, 2.0, 0.0]]), t([[3.0, 1.0, 0.0]])
    f = lambda m: losses.spo_plus_topk(m, r, k=1)
    assert float(f(mu_hat)) == 4.0
    torch.testing.assert_close(grad(f, mu_hat), t([[-2.0, 2.0, 0.0]]))


def test_spo_plus_matches_definition_and_finite_differences():
    for k in (1, 5):
        mu_hat, r = random_case(seed=k)
        # value: max over top-k portfolios of v'w minus v'w_r, by brute force on the sort
        v = 2 * mu_hat - r
        top_v = v.sort(-1, descending=True).values[:, :k].mean(-1)
        v_at_wr = (v * losses.topk_weights(r, k)).sum(-1)
        f = lambda m: losses.spo_plus_topk(m, r, k)
        torch.testing.assert_close(f(mu_hat), (top_v - v_at_wr).mean())
        # gradient: tie-free random scores, so SPO+ is linear nearby and FD is exact
        torch.testing.assert_close(grad(f, mu_hat), finite_diff(f, mu_hat), atol=1e-8, rtol=0)
        assert (losses.spo_plus_topk(mu_hat, r, k) >= 0)


def test_listmle_hand_example():
    mu_hat, r = t([[1.0, 2.0, 0.0]]), t([[3.0, 1.0, 0.0]])
    full = lambda m: losses.listmle(m, r, k=3)
    assert abs(float(full(mu_hat)) - 1.5345) < 1e-4
    assert abs(float(losses.listmle(mu_hat, r, k=1)) - 1.4076) < 1e-4
    torch.testing.assert_close(grad(full, mu_hat), t([[-0.7553, 0.5460, 0.2092]]), atol=1e-4, rtol=0)


def test_listmle_finite_differences_and_temperature():
    mu_hat, r = random_case(seed=3)
    f = lambda m: losses.listmle(m, r, k=5, temperature=0.01)
    torch.testing.assert_close(grad(f, mu_hat), finite_diff(f, mu_hat), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(losses.listmle(mu_hat, r, 5, temperature=0.01),
                               losses.listmle(100 * mu_hat, r, 5))


def test_qp_regret_finite_differences():
    mu_hat, r = random_case(months=3, seed=4)
    mu_hat = 0.3 * mu_hat  # mid-SNR scale, so several assets are held
    f = lambda m: losses.qp_regret(m, r, SIGMA, 10.0)
    torch.testing.assert_close(grad(f, mu_hat), finite_diff(f, mu_hat, eps=1e-8), atol=1e-5, rtol=1e-4)


def test_qp_regret_is_realized_regret_up_to_a_constant():
    mu_hat, r = random_case(months=6, seed=5)
    lam = 10.0
    U = lambda w: (r * w).sum(-1) - lam * ((w @ SIGMA) * w).sum(-1)
    best = U(qp.solve(r, SIGMA, lam))
    regret = (best - U(qp.solve(mu_hat, SIGMA, lam))).mean()
    torch.testing.assert_close(losses.qp_regret(mu_hat, r, SIGMA, lam), regret - best.mean())
    assert regret >= 0


def test_all_losses_shift_invariant():
    mu_hat, r = random_case(seed=6)
    shift = t(np.random.default_rng(7).standard_normal((4, 1)))
    for f in (losses.mse,
              lambda m, r: losses.listmle(m, r, 5),
              lambda m, r: losses.spo_plus_topk(m, r, 5),
              lambda m, r: losses.qp_regret(0.3 * m, r, SIGMA, 10.0)):
        torch.testing.assert_close(f(mu_hat + shift, r), f(mu_hat, r))
