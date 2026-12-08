import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as ev  # noqa: E402

K = 8   # small universes in these tests


def random_frame(days=30, n=40, seed=0, oracle=False):
    """(date, permno, v_hat, c, ret) with a changing universe; c is volatility, v_hat a
    forecast variance (exactly c^2 for the oracle)."""
    rng = np.random.default_rng(seed)
    rows = []
    for date in pd.bdate_range("2020-01-02", periods=days):
        for p in rng.choice(np.arange(1000, 1000 + n + 10), n, replace=False):
            log_var = rng.normal(-3, 0.7)
            v_hat = np.exp(log_var) if oracle else np.exp(log_var + rng.normal(0, 0.5))
            rows.append((date, int(p), float(v_hat), float(np.exp(log_var / 2)), float(rng.normal(0, 0.02))))
    return pd.DataFrame(rows, columns=["date", "permno", "v_hat", "c", "ret"]).sort_values(["date", "permno"], ignore_index=True)


@pytest.mark.parametrize("rule", ev.RULES)
def test_oracle_regret_zero_and_all_regret_nonnegative(rule):
    assert np.abs(ev.daily_series(random_frame(oracle=True), rule, k=K)["regret"]).max() < 1e-12
    d = ev.daily_series(random_frame(), rule, k=K)
    assert (d["regret"] >= -1e-12).all() and d["regret"].mean() > 0
    assert (d["ew_regret"] > 0).all()


def test_topk_invariant_to_increasing_transforms_invvar_not():
    f = random_frame()
    base = ev.daily_series(f, "topk", k=K)
    for g in (np.exp, lambda v: 3 * v + 1):
        g_f = f.assign(v_hat=g(f["v_hat"]))
        pd.testing.assert_frame_equal(ev.daily_series(g_f, "topk", k=K), base)
        assert not np.allclose(ev.daily_series(g_f, "invvar")["ret"], ev.daily_series(f, "invvar")["ret"])


def test_turnover_zero_for_constant_weights_and_zero_returns():
    f = random_frame(days=1).drop(columns="date")
    f = pd.concat([f.assign(date=d) for d in pd.bdate_range("2020-01-02", periods=5)], ignore_index=True)
    f["ret"] = 0.0
    for rule in ev.RULES:
        t = ev.daily_series(f, rule, k=K)["turnover"]
        assert np.isnan(t.iloc[0]) and np.allclose(t.iloc[1:], 0)


def test_shuffling_rows_changes_nothing():
    f = random_frame()
    shuffled = f.sample(frac=1, random_state=3)
    for rule in ev.RULES:
        pd.testing.assert_frame_equal(ev.daily_series(shuffled, rule, k=K), ev.daily_series(f, rule, k=K))


def five_stock_example():
    d1, d2 = pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")
    rows = [  # date, permno, forecast variance, realized vol, return
        (d1, 1, 1.0, 3.0, 0.10), (d1, 2, 2.0, 1.0, 0.00), (d1, 3, 3.0, 2.0, 0.00),
        (d1, 4, 4.0, 5.0, 0.00), (d1, 5, 5.0, 4.0, -0.10),
        # permno 1 leaves, permno 6 enters
        (d2, 2, 1.0, 1.0, 0.02), (d2, 3, 2.0, 2.0, -0.04), (d2, 4, 4.0, 3.0, 0.00),
        (d2, 5, 5.0, 4.0, 0.00), (d2, 6, 3.0, 5.0, 0.00),
    ]
    return pd.DataFrame(rows, columns=["date", "permno", "v_hat", "c", "ret"])


def test_hand_example_topk():
    d = ev.daily_series(five_stock_example(), "topk", k=2)
    # day 1: hold 1, 2 (forecast 1, 2); true lowest c are 2, 3 -> regret (3+1)/2 - (1+2)/2 = 0.5
    # day 2: hold 2, 3, which are also the true lowest -> regret 0
    np.testing.assert_allclose(d["regret"], [0.5, 0.0])
    np.testing.assert_allclose(d["ew_regret"], [3.0 - 1.5, 3.0 - 1.5])   # mean c of all - of the 2 lowest
    np.testing.assert_allclose(d["ret"], [0.5 * 0.10, 0.5 * 0.02 - 0.5 * 0.04])
    # day-1 weights drift to 1: 0.55/1.05, 2: 0.5/1.05; day 2 holds 2, 3 at 0.5
    expected_turnover = 0.5 * (0.55 / 1.05 + abs(0.5 - 0.5 / 1.05) + 0.5)
    assert np.isnan(d["turnover"][0]) and np.isclose(d["turnover"][1], expected_turnover)
    s = ev.summarize(d)
    assert np.isclose(s["normalized_regret"], 0.25 / 1.5)
    assert np.isclose(s["annual_cost_pct"], expected_turnover * 10 / 1e4 * 252 * 100)


def test_hand_example_invvar():
    ex = five_stock_example()
    d = ev.daily_series(ex, "invvar")
    exp_ret, exp_regret, w_days = [], [], []
    for _, day in ex.groupby("date"):
        w = (1 / day["v_hat"]) / (1 / day["v_hat"]).sum()
        exp_ret.append(w @ day["ret"])
        # portfolio vol sqrt(sum w^2 c^2) minus the best, 1 / sqrt(sum 1 / c^2)
        exp_regret.append(np.sqrt((w ** 2) @ (day["c"] ** 2)) - 1 / np.sqrt((1 / day["c"] ** 2).sum()))
        w_days.append(pd.Series(w.to_numpy(), index=day["permno"]))
    np.testing.assert_allclose(d["ret"], exp_ret)
    np.testing.assert_allclose(d["regret"], exp_regret)
    assert exp_regret[0] > 0
    day1_ret = pd.Series(ex.loc[ex["date"] == ex["date"].min(), "ret"].to_numpy(), index=w_days[0].index)
    drifted = w_days[0] * (1 + day1_ret)
    drifted /= drifted.sum()
    assert np.isclose(d["turnover"][1], 0.5 * w_days[1].sub(drifted, fill_value=0).abs().sum())


def test_ties_and_calibration():
    v = np.array([1.0, 1.0, 1.0, 0.5])
    np.testing.assert_array_equal(ev.lowest(v, np.array([30, 10, 20, 40]), 2), [3, 1])
    y = np.random.default_rng(0).normal(size=1000)
    a, b = ev.calibration(2 * y + 1, y)            # y = -0.5 + 0.5 * pred
    assert np.isclose(a, -0.5) and np.isclose(b, 0.5)


def test_summary_numbers():
    daily = pd.DataFrame({"ret": [0.01, -0.02, 0.03], "turnover": [np.nan, 0.5, 0.0],
                          "regret": [1.0, 2.0, 3.0], "ew_regret": [4.0, 4.0, 4.0]})
    s = ev.summarize(daily)
    assert np.isclose(s["normalized_regret"], 0.5) and np.isclose(s["turnover"], 0.25)
    r = pd.Series([0.01, -0.02, 0.03])
    assert np.isclose(s["ann_vol_pct"], r.std() * np.sqrt(252) * 100)
    assert np.isclose(s["sharpe"], r.mean() / r.std() * np.sqrt(252))
    for bps in (10, 20):
        # first day: building from cash (0.5) is charged; divided by the gross std
        net = r - bps / 1e4 * pd.Series([0.5, 0.5, 0.0])
        assert np.isclose(s[f"net_sharpe_{bps}bps"], net.mean() / r.std() * np.sqrt(252))


def test_compare_uses_reported_rounding():
    assert ev.compare({"x": 0.5754}, {"x": "0.575"})[0][3]
    assert not ev.compare({"x": 0.5756}, {"x": "0.575"})[0][3]
    assert ev.compare({"x": 12.584}, {"x": "12.58"})[0][3]


def test_run_end_to_end(tmp_path):
    # prediction files in standardized log-variance space, as baselines_walkforward.py writes them
    rng = np.random.default_rng(1)
    f = random_frame(days=12, n=120, oracle=True)
    scalers = {"val": {"mean": -3.2, "std": 0.9}, "test": {"mean": -3.0, "std": 0.7}}   # different on purpose
    y_log = 2 * np.log(f["c"])                                  # c = exp(y_log / 2)
    noise = rng.normal(0, 0.5, len(f))
    pred_dir, sc_dir = tmp_path / "pred", tmp_path / "scalers"
    pred_dir.mkdir()
    sc_dir.mkdir()
    z = lambda v, split: (v - scalers[split]["mean"]) / scalers[split]["std"]   # noqa: E731
    for name, pred_log in (("oracle", y_log), ("noisy", y_log + noise), ("affine", 0.5 * y_log - 1)):
        parts = [f[["date", "permno"]].assign(t=0, split=s, y=z(y_log, s), pred=z(pred_log, s), method=name)
                 for s in ("test", "val")]                     # val: same days, its own scaler
        pd.concat(parts).to_parquet(pred_dir / f"baseline_{name}.parquet", index=False)
        (sc_dir / f"baseline_{name}.json").write_text(json.dumps({"y_scaler": scalers}))
    f[["date", "permno", "ret"]].to_parquet(tmp_path / "clean.parquet", index=False)

    table, info, _ = ev.run(pred_dir, sc_dir, tmp_path / "clean.parquet", tmp_path / "out", k=K)
    t = table.set_index(["method", "rule"])
    names = ("hindsight", "noisy", "affine", "equal_weight")
    assert set(t.index) == {(m, r) for m in names for r in ev.RULES}
    assert np.allclose(t.loc["hindsight", "normalized_regret"], 0)
    assert np.allclose(t.loc["equal_weight", "normalized_regret"], 1)
    assert (t.loc["noisy", "normalized_regret"] > 0).all()
    # calibration (in log variance): the hindsight forecast needs none; an affine forecast is
    # fully recovered even though val and test are standardized differently
    h, a = t.loc[("hindsight", "topk")], t.loc[("affine", "topk")]
    assert np.isclose(h["calib_a"], 0, atol=1e-12) and np.isclose(h["calib_b"], 1) and h["raw_nmse"] == 0
    assert a["raw_nmse"] > 0.1 and np.isclose(a["calibrated_nmse"], 0, atol=1e-12) and np.isclose(a["rank_corr"], 1)
    assert np.isclose(a["calib_b"], 2) and np.isclose(a["calib_a"], 2)    # y_log = 2 + 2 * pred_log
    # top-k only depends on the order, so the affine forecast is as good as hindsight there
    assert np.isclose(t.loc[("affine", "topk"), "normalized_regret"], 0, atol=1e-12)
    assert info["test_days"] == 12 and info["test_rows"] == len(f) and info["k"] == K

    csv = pd.read_csv(tmp_path / "out" / "baseline_portfolio_metrics.csv")
    assert list(csv.columns) == ev.COLUMNS
    assert len(list((tmp_path / "out" / "daily").glob("*.parquet"))) == 8
    one = ev.evaluate(pred_dir / "baseline_noisy.parquet", sc_dir / "baseline_noisy.json", "topk", k=K,
                      returns=f[["date", "permno", "ret"]])
    assert np.isclose(one["normalized_regret"], t.loc[("noisy", "topk"), "normalized_regret"])
