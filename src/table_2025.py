"""One table for every model on the 2025 test year, with bootstrap intervals.

    python src/table_2025.py test2025_small test2025_zeroshot test2025_chronos ...

Reads each results/<name>/ written by grid_sweep.py (the chosen grid point per cell, as in
grid_analysis.py) and its saved test forecasts, and scores the same forecasts twice with the
grid's own code (experiment.evaluate, metrics.backtest):
  unfiltered : every test row; realized variance floored at lo, no cap
  filtered   : the grid's filter on test (lags and target inside the training thresholds);
               each day's portfolio is built from the filtered stocks
Columns are tab:loss's: calibrated NMSE (a + b s fit on val), rank correlation, normalized
regret, turnover, annualized vol %, annual cost %, Sharpe, net Sharpe (10 bps; net mean over
gross vol). Cells are means over seeds. Two references: equal weight on all stocks, and the
portfolio chosen with realized variance.

Intervals: circular block bootstrap over test days (blocks of 21, 10,000 draws), the same
draws for every model, of the seed-averaged statistic; also of its difference from OLS. They
cover day-to-day sampling in one year, not other years, and not retraining.

Writes results/test2025_tables/{unfiltered,filtered}.csv, rank_changes.csv and summary.md.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import experiment
import metrics
import panel_2025
import rules
from baselines import BASELINES
from grid_analysis import md_table
from grid_sweep import read, select

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "test2025_tables"
K, COST_BPS, BLOCK, DRAWS, DAYS = 100, experiment.COST_BPS, 21, 10_000, 252
POINT = {"nmse": "test_nmse", "nmse_cal": "nmse_cal", "rank": "test_rank_corr", "regret": "test_norm_regret",
         "turnover": "test_turnover", "vol_pct": "vol_pct", "cost_pct": "cost_pct", "sharpe": "test_sharpe",
         "net_sharpe": "net_sharpe"}
BETTER_HIGH = {"rank", "sharpe", "net_sharpe"}
CI = ("turnover", "sharpe", "net_sharpe")
VIEWS = ("unfiltered", "filtered")


def load_runs(name, root=ROOT):
    """Final runs of one sweep: baselines, and each cell's chosen grid point at every seed."""
    d = root / "results" / name
    tune, seeds = read(d / "tune.jsonl"), read(d / "seeds.jsonl")
    runs = [r for r in tune if r["loss"] in BASELINES and r.get("status", "ok") == "ok"]
    for cell, r in select(tune, seeds).items():
        runs.append(r)
        runs += [s for s in seeds if s.get("status", "ok") == "ok" and (s["model"], s["optimizer"], s["loss"]) == cell
                 and (s["lr"], s["weight_decay"]) == (r["lr"], r["weight_decay"])]
    return [{**r, "dir": d, "method": method(r)} for r in runs]


def method(r):
    if "model" not in r:
        return r["loss"]
    if r["lr"] == 0:
        return f"{r['model']} zero-shot"
    return f"{r['model']} {r['loss']}"


def daily(weights, ret, cost=COST_BPS / 1e4):
    """(gross, net, turnover) per day from the grid's backtest; its net return subtracts
    cost x turnover, so turnover is (gross - net) / cost. Day 0 builds from cash."""
    _, gross = metrics.backtest(weights, ret, 1)
    _, net = metrics.backtest(weights, ret, 1, cost=cost)
    return gross, net, (gross - net) / cost


def score(data, rule, s, a=0.0, b=1.0):
    """tab:loss metrics and daily series of forecasts s on data's test rows."""
    days = data.days("test")
    y, m = data.target(days), data.mask[days]
    out = experiment.evaluate(rule, data, s, days, "test_")
    out["nmse_cal"] = metrics.nmse(a + b * s, y, m)
    gross, net, turn = daily(rule.weights(np.exp(s / 2), m), data.ret[days + 1])
    return finish(out), gross, net, turn


def finish(out):
    out["vol_pct"] = 100 * out["test_ann_vol"]
    out["cost_pct"] = 100 * (out["test_ann_return"] - out["test_net_ann_return"])
    out["net_sharpe"] = out["test_net_ann_return"] / out["test_ann_vol"]
    return {k: out.get(v, np.nan) for k, v in POINT.items()}


def equal_weight(data, rule):
    days = data.days("test")
    w, ret = rule.baseline(data.mask.shape[1], data.mask[days]), data.ret[days + 1]
    gross, net, turn = daily(w, ret)
    g, _ = metrics.backtest(w, ret, 1)
    n, _ = metrics.backtest(w, ret, 1, cost=COST_BPS / 1e4)
    out = {f"test_{k}": v for k, v in g.items()}
    out.update(test_net_ann_return=n["ann_return"], test_norm_regret=1.0)
    return finish(out), gross, net, turn


def block_draws(n_days, block=BLOCK, draws=DRAWS, seed=0):
    """(draws, n_days) day indices: circular blocks of consecutive days."""
    starts = np.random.default_rng(seed).integers(0, n_days, (draws, -(-n_days // block)))
    return ((starts[..., None] + np.arange(block)) % n_days).reshape(draws, -1)[:, :n_days]


def stats(gross, net, turn, idx=None, chunk=1000):
    """(turnover, Sharpe, net Sharpe) of the series, or of each resample in idx. Turnover
    leaves out day 0, as the grid's does."""
    turn = np.r_[np.nan, turn[1:]]
    if idx is None:
        idx = np.arange(len(gross))[None]
    out = []
    for i in range(0, len(idx), chunk):
        j = idx[i:i + chunk]
        g = gross[j]
        sd = g.std(1, ddof=1)
        out.append(np.stack([np.nanmean(turn[j], 1), g.mean(1) / sd * np.sqrt(DAYS),
                             net[j].mean(1) / sd * np.sqrt(DAYS)], 1))
    return np.concatenate(out)


def table(runs, data, rule, draws=DRAWS, block=BLOCK):
    """One row per method on this view of the panel."""
    days = data.days("test")
    items = [(r["method"], lambda r=r: score(data, rule, np.load(r["dir"] / "forecasts" / r["forecast_file"]).astype(float),
                                             r["cal_a"], r["cal_b"])) for r in runs]
    items += [("equal weight", lambda: equal_weight(data, rule)),
              ("realized variance", lambda: score(data, rule, data.target(days)))]
    idx = block_draws(len(days), block, draws)
    point, boot = {}, {}
    for name, fn in items:
        p, *series = fn()
        np.testing.assert_allclose(stats(*series)[0], [p["turnover"], p["sharpe"], p["net_sharpe"]], rtol=1e-6)
        point.setdefault(name, []).append(p)
        boot[name] = boot.get(name, 0) + stats(*series, idx)
    rows = []
    for name, ps in point.items():
        n = len(ps)
        row = {"method": name, "seeds": n, **pd.DataFrame(ps).mean().to_dict()}
        for c, metric in enumerate(CI):
            row[metric + "_lo"], row[metric + "_hi"] = np.percentile(boot[name][:, c] / n, [2.5, 97.5])
            if "ols" in boot:
                diff = boot[name][:, c] / n - boot["ols"][:, c] / len(point["ols"])
                row[f"{metric}_minus_ols_lo"], row[f"{metric}_minus_ols_hi"] = np.percentile(diff, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def rank_changes(a, b, skip=("equal weight", "realized variance")):
    """Per metric: methods' ranks in both tables, their Kendall tau, and whether any pair of
    methods swaps order."""
    rows, detail = [], {}
    for metric in POINT:
        x, y = (t[~t["method"].isin(skip)].set_index("method")[metric] for t in (a, b))
        x, y = x.dropna(), y.dropna()
        y = y.reindex(x.index)
        hi = metric in BETTER_HIGH
        rx, ry = x.rank(ascending=not hi), y.rank(ascending=not hi)
        i, j = np.triu_indices(len(x), 1)
        s = np.sign(rx.to_numpy()[i] - rx.to_numpy()[j]) * np.sign(ry.to_numpy()[i] - ry.to_numpy()[j])
        rows.append({"metric": metric, "methods": len(x), "pairs_that_swap": int((s < 0).sum()), "pairs": len(s),
                     "kendall_tau": float(s.mean()) if len(s) else np.nan,
                     "best_unfiltered": rx.idxmin(), "best_filtered": ry.idxmin(), "same_ranking": bool((rx == ry).all())})
        detail[metric + "_rank_unfiltered"], detail[metric + "_rank_filtered"] = rx, ry
    return pd.DataFrame(rows), pd.DataFrame(detail)


def fmt_ci(t, metric, dec):
    return [f"{v:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]" for v, lo, hi in zip(t[metric], t[metric + "_lo"], t[metric + "_hi"])]


def display(t):
    out = t[["method", "seeds", "nmse_cal", "rank", "regret", "vol_pct", "cost_pct"]].copy()
    for metric, dec in (("turnover", 3), ("sharpe", 2), ("net_sharpe", 2)):
        out[metric + " [95% CI]"] = fmt_ci(t, metric, dec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="results/<name> directories")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--draws", type=int, default=DRAWS)
    args = ap.parse_args()
    data, rule = panel_2025.get(1), rules.BottomK(args.k)
    runs = [r for n in args.names for r in load_runs(n)]
    if not runs:
        raise SystemExit(f"no finished runs in {args.names}")
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# 2025 test year", "", panel_2025.describe(data, args.k), "",
          f"k = {args.k}, cost {COST_BPS:g} bps, {BLOCK}-day blocks, {args.draws:,} draws. Sweeps: {', '.join(args.names)}", ""]
    tabs = {}
    for view in VIEWS:
        d = data if view == "unfiltered" else data.filtered()
        tabs[view] = table(runs, d, rule, args.draws)
        tabs[view].to_csv(OUT / f"{view}.csv", index=False)
        md += [f"## {view}", "", md_table(display(tabs[view]), index=False), ""]
    changes, ranks = rank_changes(tabs["unfiltered"], tabs["filtered"])
    ranks.to_csv(OUT / "rank_changes.csv")
    md += ["## Does the ranking of methods change between the two?", "", md_table(changes, index=False), ""]
    (OUT / "summary.md").write_text("\n".join(md))
    (OUT / "info.json").write_text(json.dumps({"git_commit": experiment.git_commit(), "sweeps": args.names, "k": args.k,
                                               "draws": args.draws, "block": BLOCK}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
