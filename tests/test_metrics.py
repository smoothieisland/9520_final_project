import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import metrics  # noqa: E402
import rules  # noqa: E402
from synth import random_corr  # noqa: E402

N = 25
RNG = np.random.default_rng(0)
LOG_V = np.log(0.04) + 0.5 * RNG.standard_normal((4000, N))  # realized log variance
NOISE = RNG.standard_normal((4000, N))
S_HAT = LOG_V + 0.3 * NOISE  # forecast log variance
SIG = np.exp(LOG_V / 2)      # realized volatility
MASK = RNG.random((4000, N)) < 0.8
MASK[:, :6] = True           # at least k eligible every day
BOTTOM = rules.BottomK(5)


def test_oracle_has_zero_regret():
    for mask in (None, MASK):
        d = metrics.decision_metrics(BOTTOM, LOG_V, SIG, mask)  # scores in log variance: P1
        assert abs(d["regret"]) < 1e-15 and abs(d["norm_regret"]) < 1e-12
        assert d["oracle_edge"] > 0


def test_regret_nonnegative_every_day():
    for mask in (None, MASK):
        u_o = BOTTOM.utility(BOTTOM.weights(SIG, mask), SIG)
        u_m = BOTTOM.utility(BOTTOM.weights(S_HAT, mask), SIG)
        assert (u_o - u_m >= -1e-15).all()


def test_uninformative_scores_have_normalized_regret_one():
    # random bottom-k is the equal-weight baseline on average
    for mask in (None, MASK):
        d = metrics.decision_metrics(BOTTOM, NOISE, SIG, mask)
        assert abs(d["norm_regret"] - 1) < 0.03
    # min-var with equal forecasts is its baseline exactly
    mv = rules.MinVar(random_corr(N))
    d = metrics.decision_metrics(mv, np.ones((40, N)), SIG[:40], MASK[:40])
    assert abs(d["norm_regret"] - 1) < 1e-10 and d["oracle_edge"] > 0


def test_masked_targets_may_be_nan():
    sig_nan = np.where(MASK, SIG, np.nan)
    d = metrics.decision_metrics(BOTTOM, np.where(MASK, S_HAT, np.nan), sig_nan, MASK)
    assert d == metrics.decision_metrics(BOTTOM, S_HAT, SIG, MASK)
    log_v_nan = np.where(MASK, LOG_V, np.nan)
    assert metrics.prediction_metrics(S_HAT, log_v_nan, MASK) == metrics.prediction_metrics(S_HAT, LOG_V, MASK)


def test_selection_error_equals_bottomk_regret():
    # P3: exact decomposition when the realized volatilities have no ties
    for mask in (None, MASK):
        c = metrics.cutoff_metrics(S_HAT, LOG_V, k=5, mask=mask)
        d = metrics.decision_metrics(BOTTOM, S_HAT, SIG, mask)
        np.testing.assert_allclose(c["selection_error"], d["regret"], rtol=1e-12)
        assert 0 < c["n_swaps"] <= 5 and c["local_mse"] > 0
        perfect = metrics.cutoff_metrics(LOG_V, LOG_V, k=5, mask=mask)
        assert perfect["n_swaps"] == 0 and perfect["selection_error"] == 0


def test_prediction_metrics():
    p = metrics.prediction_metrics(S_HAT, LOG_V)
    np.testing.assert_allclose(p["mse"], 0.09, rtol=0.03)
    np.testing.assert_allclose(p["nmse"], 0.09 / 0.25, rtol=0.03)
    # NMSE is the same in the paper's standardized space
    a, b = 1.7, -3.0
    np.testing.assert_allclose(metrics.nmse(a * S_HAT + b, a * LOG_V + b), p["nmse"], rtol=1e-12)
    assert metrics.qlike(LOG_V, LOG_V) == 0 and p["qlike"] > 0
    assert metrics.rank_corr(np.exp(LOG_V), LOG_V) == 1.0  # monotone transform
    assert abs(metrics.rank_corr(-LOG_V, LOG_V) + 1) < 1e-12
    assert 0 < p["rank_corr"] < 1


def test_masked_rank_corr_matches_eligible_subset():
    ok = MASK[:20]
    expected = np.mean([np.corrcoef(np.argsort(np.argsort(S_HAT[d, ok[d]])),
                                    np.argsort(np.argsort(LOG_V[d, ok[d]])))[0, 1] for d in range(20)])
    np.testing.assert_allclose(metrics.rank_corr(S_HAT[:20], LOG_V[:20], ok), expected, rtol=1e-12)


def test_backtest_by_hand():
    # two stocks, h = 2: hold (1/2, 1/2), stock 0 gains 10% on day 1, then rebalance to (1, 0)
    w = np.array([[0.5, 0.5], [1.0, 0.0]])
    ret = np.array([[0.1, 0.0], [0.0, 0.0], [0.02, np.nan], [0.0, 0.0]])
    s, daily = metrics.backtest(w, ret, h=2)
    np.testing.assert_allclose(daily, [0.05, 0.0, 0.02, 0.0])
    # drifted pre-trade weights (0.55/1.05, 0.5/1.05); one-way turnover to (1, 0)
    np.testing.assert_allclose(s["turnover"], 0.5 * (1 - 0.55 / 1.05 + 0.5 / 1.05))
    s_net, daily_net = metrics.backtest(w, ret, h=2, cost=0.001)
    np.testing.assert_allclose(daily_net[[0, 2]], [0.05 - 0.0005, 0.02 - 0.001 * s["turnover"]])


def test_bottomk_turnover_is_share_of_names_replaced():
    # P4: without drift, equal-weight bottom-k turnover is |S_t \ S_{t-h}| / k
    k, h = 5, 3
    w = BOTTOM.weights(S_HAT[:30])
    s, _ = metrics.backtest(w, np.zeros((30 * h, N)), h)
    held = w > 0
    replaced = (held[1:] & ~held[:-1]).sum(-1) / k
    np.testing.assert_allclose(s["turnover"], replaced.mean())
