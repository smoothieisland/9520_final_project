import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import topk  # noqa: E402


def random_mu(seed=0, months=200, n=25):
    return np.random.default_rng(seed).normal(0.006, 0.02, size=(months, n))


def test_regret_zero_when_scores_equal_mu():
    mu = random_mu()
    for k in (1, 5, 25):
        np.testing.assert_array_equal(topk.topk_regret(mu, mu, k), 0.0)


def test_regret_invariant_to_strictly_increasing_transform():
    mu = random_mu(1)
    scores = mu + np.random.default_rng(2).normal(0, 0.02, size=mu.shape)
    base = topk.topk_regret(scores, mu, 5)
    assert base.mean() > 0  # noisy scores should lose something
    for g in (lambda s: 3 * s - 7, np.exp, lambda s: s ** 3, np.arctan, lambda s: np.exp(50 * s)):
        np.testing.assert_array_equal(topk.topk_regret(g(scores), mu, 5), base)


def test_regret_nonnegative_and_ties_go_to_lowest_index():
    mu = random_mu(3)
    scores = np.random.default_rng(4).normal(size=mu.shape)
    assert (topk.topk_regret(scores, mu, 5) >= -1e-15).all()
    tied = np.array([[1.0, 2.0, 2.0, 2.0, 0.0]])
    np.testing.assert_array_equal(topk.topk_indices(tied, 2), [[1, 2]])
    np.testing.assert_allclose(topk.topk_weights(tied, 2), [[0, 0.5, 0.5, 0, 0]])


def test_listmle_matches_hand_computation():
    # exp(s) = [1, 2, 3, 4]; r orders assets as pi = (0, 2, 3, 1), so exp(s) in pi order
    # is 1, 3, 4, 2 and the tail sums are 10, 9, 6, 2.
    #   k = 2: -[log(1/10) + log(3/9)]                    = log 30
    #   k = 4: -[log(1/10) + log(3/9) + log(4/6) + log(2/2)] = log 45
    s = torch.log(torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64))
    r = torch.tensor([[0.4, 0.1, 0.3, 0.2]], dtype=torch.float64)
    assert math.isclose(float(topk.listmle_loss(s, r, k=2)), math.log(30), rel_tol=1e-12)
    assert math.isclose(float(topk.listmle_loss(s, r, k=4)), math.log(45), rel_tol=1e-12)


def test_listmle_averages_over_months():
    s = torch.log(torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 2, dtype=torch.float64))
    r = torch.tensor([[0.4, 0.1, 0.3, 0.2], [0.2, 0.3, 0.1, 0.4]], dtype=torch.float64)
    # month 2: pi = (3, 1, 0, 2), exp(s) in order 4, 2, 1, 3, tails 10, 6
    expected = (math.log(30) + -(math.log(4 / 10) + math.log(2 / 6))) / 2
    assert math.isclose(float(topk.listmle_loss(s, r, k=2)), expected, rel_tol=1e-12)


def test_rank_corr_extremes():
    mu = random_mu(5)
    assert math.isclose(topk.rank_corr(mu, mu), 1.0)
    assert math.isclose(topk.rank_corr(-mu, mu), -1.0)
    assert topk.rank_corr(np.zeros_like(mu), mu) == 0.0
