import sys
from pathlib import Path

import cvxpy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import rules  # noqa: E402

SIGMA = data.load_calibration()["Sigma"]
N = 25


def test_topk_weights_and_tie_breaking():
    rule = rules.TopK(5)
    s = np.random.default_rng(0).standard_normal((100, N))
    w = rule.weights(s)
    np.testing.assert_allclose(w.sum(-1), 1)
    assert ((w > 0).sum(-1) == 5).all()
    top = np.argsort(-s, axis=-1)[:, :5]
    assert (np.take_along_axis(w, top, -1) == 0.2).all()
    # all tied: the five lowest indices
    np.testing.assert_array_equal(rule.weights(np.zeros((1, N)))[0, :5], 0.2)


def test_topk_invariant_to_increasing_transforms():
    # P1: strictly increasing transforms preserve the top-k portfolio
    rule = rules.TopK(5)
    s = np.random.default_rng(1).standard_normal((200, N))
    for f in (np.exp, lambda x: 3 * x - 7, lambda x: x ** 3, np.arctan):
        np.testing.assert_array_equal(rule.weights(f(s)), rule.weights(s))


def test_mvo_baseline_is_minimum_variance():
    rule = rules.MVO(SIGMA, lam=10.0)
    w0 = rule.baseline(N)
    x = cp.Variable(N)
    cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(SIGMA))), [x >= 0, cp.sum(x) == 1]).solve()
    np.testing.assert_allclose(w0, x.value, atol=1e-4)
    assert w0 @ SIGMA @ w0 <= x.value @ SIGMA @ x.value + 1e-14


def test_mvo_not_invariant_to_increasing_transforms():
    # P1's converse: magnitude-based weights can change under monotone transforms
    rule = rules.MVO(SIGMA, lam=10.0)
    s = 0.003 * np.random.default_rng(2).standard_normal((50, N))
    assert np.abs(rule.weights(3 * s) - rule.weights(s)).max() > 0.1


def test_utilities():
    r = np.random.default_rng(3).standard_normal((10, N))
    w = rules.TopK(5).weights(r)
    np.testing.assert_allclose(rules.TopK(5).utility(w, r), (w * r).sum(-1))
    mvo = rules.MVO(SIGMA, lam=10.0)
    w = mvo.weights(0.003 * r)
    np.testing.assert_allclose(mvo.utility(w, r),
                               [w[i] @ r[i] - 10.0 * w[i] @ SIGMA @ w[i] for i in range(10)])
