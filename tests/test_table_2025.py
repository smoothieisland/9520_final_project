import json

import numpy as np
import pandas as pd

import experiment
import metrics
import panel_2025
import rules
import table_2025
from test_panel_2025 import build

D, RULE = build(), rules.BottomK(3)


def test_daily_series_reproduce_the_grids_summary():
    days = D.days("test")
    s = D.past_log_mean(days, 5)
    p, gross, net, turn = table_2025.score(D, RULE, s)
    ref = experiment.evaluate(RULE, D, s, days, "test_")
    got = table_2025.stats(gross, net, turn)[0]
    np.testing.assert_allclose(got, [ref["test_turnover"], ref["test_sharpe"], ref["test_net_ann_return"] / ref["test_ann_vol"]], rtol=1e-8)
    w = RULE.weights(np.exp(s / 2), D.mask[days])
    np.testing.assert_allclose(turn[0], 0.5)            # from cash
    assert p["regret"] == ref["test_norm_regret"]
    np.testing.assert_allclose(p["cost_pct"], 100 * (gross - net).mean() * 252)
    assert np.isclose(metrics.backtest(w, D.ret[days + 1], 1)[0]["turnover"], turn[1:].mean())


def test_references():
    days = D.days("test")
    p, *_ = table_2025.score(D, RULE, D.target(days))
    assert abs(p["regret"]) < 1e-12 and p["nmse"] == 0 and np.isclose(p["rank"], 1)
    e, *_ = table_2025.equal_weight(D, RULE)
    assert e["regret"] == 1 and np.isnan(e["nmse"])


def test_block_draws_are_consecutive_days():
    idx = table_2025.block_draws(50, block=7, draws=200)
    assert idx.shape == (200, 50) and idx.min() == 0 and idx.max() == 49
    step = np.diff(idx, axis=1) % 50
    inside = np.ones(49, dtype=bool)
    inside[6::7] = False                                # boundaries between blocks
    assert (step[:, inside] == 1).all()
    np.testing.assert_array_equal(idx, table_2025.block_draws(50, block=7, draws=200))


def test_bootstrap_interval_covers_a_known_mean():
    r = np.random.default_rng(0)
    g = r.normal(0.001, 0.01, 2000)
    b = table_2025.stats(g, g - 1e-4, np.full(2000, 0.2), table_2025.block_draws(2000, 21, 2000))
    assert np.allclose(b[:, 0], 0.2)
    lo, hi = np.percentile(b[:, 1], [2.5, 97.5])
    point = table_2025.stats(g, g, np.full(2000, 0.2))[0, 1]
    assert lo < point < hi
    se = np.sqrt(252 / 2000)                            # iid standard error of an annual Sharpe
    assert 0.6 < (hi - lo) / (2 * 1.96 * se) < 1.4


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(panel_2025._CACHE, "panel", D)
    d = tmp_path / "results" / "small"
    (d / "forecasts").mkdir(parents=True)
    base = {"h": 1, "rule": "bottomk", "k": 3, "pipeline": "test2025", "forecast_dir": str(d / "forecasts")}
    fit = {"max_epochs": 2, "patience": 2, "batch_days": 32}
    tune = [experiment.run_one({"seed": 0, "loss": b, **base}) for b in ("ols", "har", "trailing", "ewma")]
    cell = {"model": "linear", "optimizer": "adamw", "loss": "mse", "weight_decay": 0.0}
    tune += [experiment.run_one({"seed": 0, **cell, "lr": lr, **base}, **fit) for lr in (1e-3, 1e-2)]
    best = min((r for r in tune if "model" in r), key=lambda r: r["val_loss"])
    seeds = [experiment.run_one({"seed": 1, **cell, "lr": best["lr"], **base}, **fit)]
    for name, rs in (("tune", tune), ("seeds", seeds)):
        (d / f"{name}.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "grid"}) + "\n" for r in rs))
    runs = table_2025.load_runs("small", tmp_path)
    assert sorted(r["method"] for r in runs) == ["ewma", "har", "linear mse", "linear mse", "ols", "trailing"]
    tabs = {v: table_2025.table(runs, D if v == "unfiltered" else D.filtered(), RULE, draws=200) for v in table_2025.VIEWS}
    t = tabs["unfiltered"].set_index("method")
    assert t.loc["linear mse", "seeds"] == 2 and set(t.index) >= {"equal weight", "realized variance"}
    one = next(r for r in tune if r["loss"] == "ols")   # the table equals run_one's own numbers (float32 forecasts)
    np.testing.assert_allclose(t.loc["ols", ["nmse_cal", "rank", "regret", "turnover", "sharpe"]].astype(float),
                               [one["test_nmse_cal"], one["test_rank_corr"], one["test_norm_regret"], one["test_turnover"], one["test_sharpe"]], rtol=1e-4)
    assert (t["net_sharpe_lo"] <= t["net_sharpe_hi"]).all()
    assert np.allclose(t.loc["ols", ["sharpe_minus_ols_lo", "sharpe_minus_ols_hi"]].astype(float), 0)
    changes, ranks = table_2025.rank_changes(tabs["unfiltered"], tabs["filtered"])
    assert len(changes) == len(table_2025.POINT) and len(ranks) == 5
    same, _ = table_2025.rank_changes(tabs["unfiltered"], tabs["unfiltered"])
    assert same["same_ranking"].all() and (same["pairs_that_swap"] == 0).all()
    assert len(table_2025.display(tabs["filtered"])) == len(t)


def test_zero_shot_label():
    assert table_2025.method({"model": "m", "loss": "mse", "lr": 0.0}) == "m zero-shot"
    assert table_2025.method({"loss": "ols"}) == "ols"
    assert pd.isna(table_2025.POINT.get("nothing", np.nan))
