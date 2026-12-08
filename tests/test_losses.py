import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import losses  # noqa: E402
import rules  # noqa: E402
from synth import random_corr  # noqa: E402

N = 25
R = torch.tensor(random_corr(N))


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


def random_case(days=4, seed=0):
    """Forecast and realized log variance around 20% annualized volatility."""
    rng = np.random.default_rng(seed)
    log_v = np.log(0.04) + 0.5 * rng.standard_normal((days, N))
    return t(log_v + 0.3 * rng.standard_normal((days, N))), t(log_v)


def random_mask(days=4, seed=0, n_eligible=18):
    """Exactly n_eligible stocks per day, so the eligible entries compact to a dense array."""
    rng = np.random.default_rng(seed)
    m = np.zeros((days, N), dtype=bool)
    for d in range(days):
        m[d, rng.choice(N, n_eligible, replace=False)] = True
    return torch.tensor(m)


def compact(x, m):
    return x[m].reshape(m.shape[0], -1)


def test_mse():
    s_hat, log_v = random_case(seed=1)
    torch.testing.assert_close(losses.mse(s_hat, log_v), ((s_hat - log_v) ** 2).mean())


def test_spo_plus_hand_example():
    # c_hat = (2, 1, 3), c = (1, 3, 2), k = 1: w_c = e0, u = 2 c_hat - c = (3, -1, 4), w_u = e1,
    # SPO+ = u0 - u1 = 4, d/dc_hat = 2(w_c - w_u) = (2, -2, 0), d/ds_hat = that * c_hat / 2
    s_hat, log_v = 2 * torch.log(t([[2.0, 1.0, 3.0]])), 2 * torch.log(t([[1.0, 3.0, 2.0]]))
    f = lambda s: losses.spo_plus_bottomk(s, log_v, k=1)
    torch.testing.assert_close(f(s_hat), t(4.0))
    torch.testing.assert_close(grad(f, s_hat), t([[2.0, -1.0, 0.0]]))


def test_spo_plus_matches_definition_and_finite_differences():
    for k in (1, 5):
        s_hat, log_v = random_case(seed=k)
        c_hat, c = torch.exp(s_hat / 2), torch.exp(log_v / 2)
        # value: max over bottom-k portfolios of (c - 2 c_hat)'w, plus 2 c_hat'w_c - c'w_c
        best = (c - 2 * c_hat).sort(-1, descending=True).values[:, :k].mean(-1)
        w_c = losses.bottomk_weights(c, k)
        value = best + (2 * c_hat * w_c).sum(-1) - (c * w_c).sum(-1)
        f = lambda s: losses.spo_plus_bottomk(s, log_v, k)
        torch.testing.assert_close(f(s_hat), value.mean())
        # gradient: tie-free random forecasts, so SPO+ is smooth nearby and FD is exact
        torch.testing.assert_close(grad(f, s_hat), finite_diff(f, s_hat), atol=1e-8, rtol=0)
        assert f(s_hat) >= 0
        assert abs(float(f(log_v))) < 1e-15  # zero at the oracle


def test_listmle_hand_example():
    # the return-ranking example with every sign flipped: ascending log_v = (-3, -1, 0)
    s_hat, log_v = t([[-1.0, -2.0, 0.0]]), t([[-3.0, -1.0, 0.0]])
    full = lambda s: losses.listmle(s, log_v, k=3)
    assert abs(float(full(s_hat)) - 1.5345) < 1e-4
    assert abs(float(losses.listmle(s_hat, log_v, k=1)) - 1.4076) < 1e-4
    torch.testing.assert_close(grad(full, s_hat), t([[0.7553, -0.5460, -0.2092]]), atol=1e-4, rtol=0)


def test_listmle_finite_differences_and_temperature():
    s_hat, log_v = random_case(seed=3)
    f = lambda s: losses.listmle(s, log_v, k=5, temperature=0.5)
    torch.testing.assert_close(grad(f, s_hat), finite_diff(f, s_hat), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(losses.listmle(s_hat, log_v, 5, temperature=0.5),
                               losses.listmle(2 * s_hat, log_v, 5))


def test_masked_losses_match_eligible_subset():
    s_hat, log_v = random_case(seed=4)
    m = random_mask(seed=4)
    log_v_nan = log_v.masked_fill(~m, float("nan"))  # targets of ineligible stocks unknown
    s_c, v_c = compact(s_hat, m), compact(log_v, m)
    cases = [(lambda s, v, mk=None: losses.mse(s, v, mk), losses.mse),
             (lambda s, v, mk=None: losses.listmle(s, v, 5, mk), lambda s, v: losses.listmle(s, v, 5)),
             (lambda s, v, mk=None: losses.listmle(s, v, 18, mk), lambda s, v: losses.listmle(s, v, 18)),
             (lambda s, v, mk=None: losses.spo_plus_bottomk(s, v, 5, mk),
              lambda s, v: losses.spo_plus_bottomk(s, v, 5))]
    for masked, dense in cases:
        torch.testing.assert_close(masked(s_hat, log_v_nan, m), dense(s_c, v_c))
        g = grad(lambda s: masked(s, log_v_nan, m), s_hat)
        assert torch.isfinite(g).all() and (g[~m] == 0).all()
        torch.testing.assert_close(compact(g, m), grad(lambda s: dense(s, v_c), s_c))


def test_too_few_eligible_raises():
    s_hat, log_v = random_case(seed=5)
    m = random_mask(seed=5, n_eligible=3)
    for f in (losses.listmle, losses.spo_plus_bottomk):
        with pytest.raises(ValueError):
            f(s_hat, log_v, 5, m)


def test_rank_losses_ignore_common_shift_mse_does_not():
    # bottom-k and ListMLE depend on the forecast only through its ranking; MSE scores the
    # level, which is the paper's objective. SPO+ scales with sigma_hat, so it sees the level.
    s_hat, log_v = random_case(seed=6)
    shift = t(np.random.default_rng(7).standard_normal((4, 1)))
    torch.testing.assert_close(losses.listmle(s_hat + shift, log_v, 5), losses.listmle(s_hat, log_v, 5))
    torch.testing.assert_close(losses.bottomk_weights(s_hat + shift, 5), losses.bottomk_weights(s_hat, 5))
    assert losses.mse(s_hat + shift, log_v) > losses.mse(s_hat, log_v)


def test_bottomk_weights_match_rule():
    s_hat, _ = random_case(seed=8)
    m = random_mask(seed=8)
    np.testing.assert_array_equal(losses.bottomk_weights(s_hat, 5, m).numpy(),
                                  rules.BottomK(5).weights(s_hat.numpy(), m.numpy()))


def test_make_loss():
    rule = rules.BottomK(5)
    s_hat, log_v = random_case(seed=9)
    torch.testing.assert_close(losses.make_loss("dfl", rule)(s_hat, log_v),
                               losses.spo_plus_bottomk(s_hat, log_v, 5))
    torch.testing.assert_close(losses.make_loss("listmle", rule, temperature=0.5)(s_hat, log_v),
                               losses.listmle(s_hat, log_v, 5, temperature=0.5))
    mv = rules.MinVar(R.numpy())
    torch.testing.assert_close(losses.make_loss("dfl", mv)(s_hat, log_v),
                               losses.minvar_regret(s_hat, log_v, R))
    torch.testing.assert_close(losses.make_loss("listmle", mv)(s_hat, log_v),
                               losses.listmle(s_hat, log_v, N))


def test_listmle_full_list_follows_each_days_eligible_count():
    s_hat, log_v = random_case(seed=10)
    m = random_mask(seed=10)
    full = losses.listmle(s_hat, log_v.masked_fill(~m, float("nan")), None, m)
    torch.testing.assert_close(full, losses.listmle(compact(s_hat, m), compact(log_v, m), 18))
    torch.testing.assert_close(losses.listmle(s_hat, log_v, None), losses.listmle(s_hat, log_v, N))


def test_minvar_regret_finite_differences():
    s_hat, log_v = random_case(days=3, seed=11)
    f = lambda s: losses.minvar_regret(s, log_v, R)  # noqa: E731
    torch.testing.assert_close(grad(f, s_hat), finite_diff(f, s_hat, eps=1e-7), atol=1e-7, rtol=1e-4)


def test_minvar_regret_is_realized_regret_up_to_a_constant():
    s_hat, log_v = random_case(days=6, seed=12)
    rule = rules.MinVar(R.numpy())
    sig, sig_hat = np.exp(log_v.numpy() / 2), np.exp(s_hat.numpy() / 2)
    cost = lambda w: -rule.utility(w, sig)  # noqa: E731
    best = cost(rule.weights(sig))
    regret = (cost(rule.weights(sig_hat)) - best).mean()
    np.testing.assert_allclose(float(losses.minvar_regret(s_hat, log_v, R)), regret + best.mean())
    assert regret >= 0


def test_minvar_regret_masked_and_shift_invariant():
    s_hat, log_v = random_case(seed=13)
    m = random_mask(seed=13)
    log_v_nan = log_v.masked_fill(~m, float("nan"))
    f = lambda s: losses.minvar_regret(s, log_v_nan, R, m)  # noqa: E731
    g = grad(f, s_hat)
    assert torch.isfinite(g).all() and (g[~m] == 0).all()
    for d in range(4):
        a = m[d]
        sub = losses.minvar_regret(s_hat[d:d + 1, a], log_v[d:d + 1, a], R[a][:, a])
        torch.testing.assert_close(losses.minvar_regret(s_hat[d:d + 1], log_v_nan[d:d + 1], R, m[d:d + 1]), sub)
    shift = t(np.random.default_rng(14).standard_normal((4, 1)))
    torch.testing.assert_close(f(s_hat + shift), f(s_hat))  # P2


def test_qlike_matches_metric_and_is_minimized_at_log_mean():
    s_hat, log_v = random_case(seed=15)
    m = random_mask(seed=15)
    torch.testing.assert_close(float(losses.qlike(s_hat, log_v, m)),
                               metrics_qlike(s_hat.numpy(), log_v.numpy(), m.numpy()))
    # a constant forecast minimizes QLIKE at log of the mean variance, not the mean log
    y = log_v[:, :1].reshape(1, -1)
    best = torch.log(torch.exp(y).mean())
    f = lambda c: float(losses.qlike(torch.full_like(y, c), y))  # noqa: E731
    assert f(best) < f(best + 0.01) and f(best) < f(best - 0.01) and f(best) < f(y.mean())
    g = grad(lambda s: losses.qlike(s, log_v.masked_fill(~m, float("nan")), m), s_hat)
    assert torch.isfinite(g).all() and (g[~m] == 0).all()


def metrics_qlike(s, y, m):
    import metrics
    return metrics.qlike(s, y, m)


def test_pairwise_brute_force_and_invariances():
    s_hat, log_v = random_case(days=3, seed=16)
    m = random_mask(days=3, seed=16)
    expected = []
    for d in range(3):
        idx = np.flatnonzero(m[d].numpy())
        terms = [np.log1p(np.exp((s_hat[d, i] - s_hat[d, j]).item() / 0.7))
                 for i in idx for j in idx if log_v[d, i] < log_v[d, j]]
        expected.append(np.mean(terms))
    f = lambda s: losses.pairwise(s, log_v.masked_fill(~m, float("nan")), m, temperature=0.7)  # noqa: E731
    np.testing.assert_allclose(float(f(s_hat)), np.mean(expected), rtol=1e-12)
    shift = t(np.random.default_rng(17).standard_normal((3, 1)))
    torch.testing.assert_close(f(s_hat + shift), f(s_hat))  # P1-style: a day's level is ignored
    g = grad(f, s_hat)
    assert torch.isfinite(g).all() and (g[~m] == 0).all()
    torch.testing.assert_close(g, finite_diff(f, s_hat), atol=1e-8, rtol=1e-6)
    assert f(log_v) < f(-log_v)  # the true ordering beats the reversed one


def test_turnover_penalty_ignores_daily_shift_and_scale_and_is_zero_when_static():
    torch.manual_seed(0)
    s = torch.randn(6, 20, dtype=torch.float64)
    m = torch.rand(6, 20) > 0.2
    p = losses.turnover_penalty(s, m)
    shifted = s * torch.rand(6, 1, dtype=torch.float64).add(0.5) + torch.randn(6, 1, dtype=torch.float64)
    assert torch.isclose(losses.turnover_penalty(shifted, m), p)
    static = s[:1].expand(6, 20)
    assert losses.turnover_penalty(static, torch.ones(6, 20, dtype=torch.bool)) < 1e-12
    s.requires_grad_(True)
    losses.turnover_penalty(s, m).backward()
    assert torch.isfinite(s.grad).all()
