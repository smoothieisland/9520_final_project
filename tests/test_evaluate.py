import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as ev  # noqa: E402


def random_frame(days=30, n=40, seed=0, oracle=False):
    """(date, permno, pv, c, ret) with a changing universe."""
    rng = np.random.default_rng(seed)
    rows = []
    for t, date in enumerate(pd.bdate_range("2020-01-02", periods=days)):
        for p in rng.choice(np.arange(1000, 1000 + n + 10), n, replace=False):
            c = float(np.exp(rng.normal(-3, 0.7)))
            pv = c if oracle else float(np.exp(np.log(c) + rng.normal(0, 0.5)))
            rows.append((date, int(p), pv, c, float(rng.normal(0, 0.02))))
    return pd.DataFrame(rows, columns=["date", "permno", "pv", "c", "ret"]).sort_values(["date", "permno"], ignore_index=True)


@pytest.mark.parametrize("rule", ev.RULES)
def test_oracle_regret_zero_and_all_regret_nonnegative(rule):
    assert np.abs(ev.daily_series(random_frame(oracle=True), rule)["regret"]).max() < 1e-12
    d = ev.daily_series(random_frame(), rule)
    assert (d["regret"] >= -1e-12).all() and d["regret"].mean() > 0
    assert (d["ew_regret"] > 0).all()


def test_topk_invariant_to_increasing_transforms_invvar_not():
    f = random_frame()
    base = ev.daily_series(f, "topk")
    for g in (np.exp, lambda v: 3 * v + 1):
        g_f = f.assign(pv=g(f["pv"]))
        pd.testing.assert_frame_equal(ev.daily_series(g_f, "topk"), base)
        assert not np.allclose(ev.daily_series(g_f, "invvar")["ret"], ev.daily_series(f, "invvar")["ret"])


def test_turnover_zero_for_constant_weights_and_zero_returns():
    f = random_frame(days=1).drop(columns="date")
    f = pd.concat([f.assign(date=d) for d in pd.bdate_range("2020-01-02", periods=5)], ignore_index=True)
    f["ret"] = 0.0
    for rule in ev.RULES:
        t = ev.daily_series(f, rule)["turnover"]
        assert np.isnan(t.iloc[0]) and np.allclose(t.iloc[1:], 0)


def test_shuffling_rows_changes_nothing():
    f = random_frame()
    shuffled = f.sample(frac=1, random_state=3)
    for rule in ev.RULES:
        pd.testing.assert_frame_equal(ev.daily_series(shuffled, rule), ev.daily_series(f, rule))


def five_stock_example():
    d1, d2 = pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")
    rows = [  # date, permno, predicted var, realized var, return
        (d1, 1, 1.0, 3.0, 0.10), (d1, 2, 2.0, 1.0, 0.00), (d1, 3, 3.0, 2.0, 0.00),
        (d1, 4, 4.0, 5.0, 0.00), (d1, 5, 5.0, 4.0, -0.10),
        # permno 1 leaves, permno 6 enters
        (d2, 2, 1.0, 1.0, 0.02), (d2, 3, 2.0, 2.0, -0.04), (d2, 4, 4.0, 3.0, 0.00),
        (d2, 5, 5.0, 4.0, 0.00), (d2, 6, 3.0, 5.0, 0.00),
    ]
    return pd.DataFrame(rows, columns=["date", "permno", "pv", "c", "ret"])


def test_hand_example_topk():
    d = ev.daily_series(five_stock_example(), "topk", k=2)
    # day 1: hold 1, 2 (pred 1, 2); true lowest c are 2, 3 -> regret (3+1)/2 - (1+2)/2 = 0.5
    # day 2: hold 2, 3, which are also the true lowest -> regret 0
    np.testing.assert_allclose(d["regret"], [0.5, 0.0])
    # equal weight regret: mean c of all - mean of the 2 lowest
    np.testing.assert_allclose(d["ew_regret"], [3.0 - 1.5, 3.0 - 1.5])
    np.testing.assert_allclose(d["ret"], [0.5 * 0.10, 0.5 * 0.02 - 0.5 * 0.04])
    # day-1 weights drift to 1: 0.55/1.05, 2: 0.5/1.05; day 2 holds 2, 3 at 0.5
    expected_turnover = 0.5 * (0.55 / 1.05 + abs(0.5 - 0.5 / 1.05) + 0.5)
    assert np.isnan(d["turnover"][0]) and np.isclose(d["turnover"][1], expected_turnover)
    assert np.isclose(ev.summarize(d)["normalized_regret"], 0.25 / 1.5)


def test_hand_example_invvar():
    ex = five_stock_example()
    d = ev.daily_series(ex, "invvar")
    exp_ret, exp_regret, w_days = [], [], []
    for _, day in ex.groupby("date"):
        w = (1 / day["pv"]) / (1 / day["pv"]).sum()
        exp_ret.append(w @ day["ret"])
        exp_regret.append((w ** 2) @ day["c"] - 1 / (1 / day["c"]).sum())
        w_days.append(pd.Series(w.to_numpy(), index=day["permno"]))
    np.testing.assert_allclose(d["ret"], exp_ret)
    np.testing.assert_allclose(d["regret"], exp_regret)
    assert exp_regret[0] > 0
    day1_ret = pd.Series(ex.loc[ex["date"] == ex["date"].min(), "ret"].to_numpy(), index=w_days[0].index)
    drifted = w_days[0] * (1 + day1_ret)
    drifted /= drifted.sum()
    assert np.isclose(d["turnover"][1], 0.5 * w_days[1].sub(drifted, fill_value=0).abs().sum())


def test_k_rule_and_ties():
    assert [ev.k_for(n) for n in (490, 502, 12, 2)] == [98, 100, 2, 1]
    assert ev.k_for(490, k=50) == 50
    pv = np.array([1.0, 1.0, 1.0, 0.5])
    np.testing.assert_array_equal(ev.lowest(pv, np.array([30, 10, 20, 40]), 2), [3, 1])


def test_summary_numbers():
    daily = pd.DataFrame({"ret": [0.01, -0.02, 0.03], "turnover": [np.nan, 0.5, 0.0],
                          "regret": [1.0, 2.0, 3.0], "ew_regret": [4.0, 4.0, 4.0]})
    s = ev.summarize(daily)
    assert np.isclose(s["normalized_regret"], 0.5) and np.isclose(s["mean_turnover"], 0.25)
    assert np.isclose(s["max_drawdown"], 1.01 * 0.98 / 1.01 - 1)
    r = pd.Series([0.01, -0.02, 0.03])
    assert np.isclose(s["sharpe"], r.mean() / r.std() * np.sqrt(252))
    net = r - 10 / 1e4 * pd.Series([0.0, 0.5, 0.0])
    assert np.isclose(s["net_sharpe_10bps"], net.mean() / net.std() * np.sqrt(252))


def test_run_end_to_end(tmp_path):
    # prediction files in standardized log-variance space, as baselines.py writes them
    rng = np.random.default_rng(1)
    f = random_frame(days=12, n=25, oracle=True)
    mean, std = -3.0, 0.7
    y = (np.log(f["c"]) - mean) / std
    pred_dir, sc_dir = tmp_path / "pred", tmp_path / "scalers"
    pred_dir.mkdir()
    sc_dir.mkdir()
    for name, pred in (("oracle", y), ("noisy", y + rng.normal(0, 0.5, len(y)))):
        df = f[["date", "permno"]].assign(t=0, split="test", y=y, pred=pred, method=name)
        val = df.head(5).assign(split="val", pred=99.0)   # val rows must be ignored
        pd.concat([df, val]).to_parquet(pred_dir / f"baseline_{name}.parquet", index=False)
        (sc_dir / f"baseline_{name}.json").write_text(json.dumps({"y_scaler": {"test": {"mean": mean, "std": std}}}))
    f[["date", "permno", "ret"]].to_parquet(tmp_path / "clean.parquet", index=False)

    table, info = ev.run(pred_dir, sc_dir, tmp_path / "clean.parquet", tmp_path / "out")
    t = table.set_index(["method", "rule"])
    assert set(t.index) == {(m, r) for m in ("oracle", "noisy", "equal_weight") for r in ev.RULES}
    assert np.allclose(t.loc["oracle", "mean_regret"], 0) and np.allclose(t.loc["equal_weight", "normalized_regret"], 1)
    assert (t.loc["noisy", "normalized_regret"] > 0).all()
    assert info["test_days"] == 12 and info["stocks_per_day"]["min"] == 25
    assert info["rows_at_floor"]["oracle"] == {"pred": 0, "realized": 0}
    assert (tmp_path / "out" / "baseline_portfolio_metrics.csv").exists()
    assert len(list((tmp_path / "out" / "daily").glob("*.parquet"))) == 6
    assert np.isclose(ev.evaluate(pred_dir / "baseline_noisy.parquet", sc_dir / "baseline_noisy.json", "topk",
                                  returns=f[["date", "permno", "ret"]])["mean_regret"],
                      t.loc[("noisy", "topk"), "mean_regret"])
