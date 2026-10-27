import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import metrics  # noqa: E402
import rules  # noqa: E402

SIGMA = data.load_calibration()["Sigma"]
N = 25
RNG = np.random.default_rng(0)
MU = 0.006 + 0.003 * RNG.standard_normal((4000, N))
NOISE = RNG.standard_normal((4000, N))
RULES = [rules.TopK(5), rules.MVO(SIGMA, lam=10.0)]


def test_oracle_scores_have_zero_regret():
    for rule in RULES:
        d = metrics.decision_metrics(rule, MU, MU)
        assert abs(d["regret"]) < 1e-15 and abs(d["norm_regret"]) < 1e-12
        assert d["oracle_edge"] > 0


def test_regret_nonnegative_every_month():
    for rule in RULES:
        scores = MU + 0.003 * NOISE
        u_o = rule.utility(rule.weights(MU), MU)
        u_m = rule.utility(rule.weights(scores), MU)
        assert (u_o - u_m >= -1e-15).all()


def test_uninformative_scores_have_normalized_regret_one():
    # MVO with constant scores is the baseline exactly; random top-k is the baseline on average
    mvo = RULES[1]
    assert abs(metrics.decision_metrics(mvo, np.zeros_like(MU), MU)["norm_regret"] - 1) < 1e-10
    d = metrics.decision_metrics(RULES[0], NOISE, MU)
    assert abs(d["norm_regret"] - 1) < 0.03


def test_selection_error_equals_topk_regret():
    # P3: exact decomposition when the true means have no ties
    scores = MU + 0.004 * NOISE
    c = metrics.cutoff_metrics(scores, MU, k=5)
    d = metrics.decision_metrics(RULES[0], scores, MU)
    np.testing.assert_allclose(c["selection_error"], d["regret"], rtol=1e-12)
    assert 0 < c["n_swaps"] <= 5
    perfect = metrics.cutoff_metrics(MU, MU, k=5)
    assert perfect["n_swaps"] == 0 and perfect["selection_error"] == 0


def test_prediction_metrics():
    scores = MU + 0.003 * NOISE
    p = metrics.prediction_metrics(scores, MU)
    assert abs(metrics.cs_mse(scores + 0.1, MU) - p["cs_mse"]) < 1e-15   # shift-invariant
    assert metrics.rank_corr(np.exp(100 * MU), MU) == 1.0              # monotone transform
    assert abs(metrics.rank_corr(-MU, MU) + 1) < 1e-12
    assert 0 < p["rank_corr"] < 1
