"""Stage 2 of the turnover-penalty experiment: the numbers, figure, and table for checkpoint.tex.

    python src/penalty_figures.py > logs/penalty_figures.txt

Reads results/turnover_penalty/runs.jsonl; the linear--QLIKE cell is taken from
results/turnover_penalty_lq (rerun at one learning rate, 0.01, where the main run mixed
0.03 with its fallback 0.01). For each model x loss, lambda* maximizes the mean validation
net Sharpe over seeds; the change from lambda = 0 is paired by seed, with a t interval.
Prints the pgfplots coordinates and the LaTeX table rows.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LOSSES = {"mse": "MSE", "qlike": "QLIKE", "pairwise": "Pairwise", "dfl": "SPO+"}
MODELS = {"linear": "Linear", "mlp": "MLP"}
ZERO_AT = 0.003  # where lambda = 0 sits on the log axis


def load():
    def read(name):
        d = pd.DataFrame([json.loads(line) for line in open(RES / name / "runs.jsonl")])
        return d[d["status"].fillna("ok") == "ok"]
    d = read("turnover_penalty")
    lq = RES / "turnover_penalty_lq" / "runs.jsonl"
    if lq.exists() and lq.stat().st_size:
        cell = (d["model"] == "linear") & (d["loss"] == "qlike")
        d = pd.concat([d[~cell], read("turnover_penalty_lq")], ignore_index=True)
    d["net"] = d["test_net_ann_return"] / d["test_ann_vol"]
    lams = sorted(d["turnover_lambda"].unique())
    n = d.groupby(["model", "loss", "turnover_lambda"]).size()
    assert (n == 5).all(), n[n != 5]
    lr = d.groupby(["model", "loss"])["lr"].transform(lambda s: s.mode()[0])
    for r in d[d["lr"] != lr].itertuples():  # divergence fallbacks
        print(f"% note: {r.model} {r.loss} lambda={r.turnover_lambda:g} seed={r.seed} at lr {r.lr:.3g}")
    return d, lams


def main():
    d, lams = load()
    mean = d.groupby(["model", "loss", "turnover_lambda"])[
        ["net", "test_turnover", "test_nmse_cal", "val_score"]].mean()

    print("% mean test net Sharpe vs lambda (lambda = 0 plotted at", ZERO_AT, ")")
    for m in MODELS:
        for loss in LOSSES:
            pts = " ".join(f"({lam if lam > 0 else ZERO_AT:g},{mean.loc[(m, loss, lam), 'net']:.4f})"
                           for lam in lams)
            print(f"{m} {loss}: {pts}")
    path = pd.read_csv(RES / "penalty_path" / "path.csv").set_index("name")
    for r in ("rolling22", "rolling100"):
        print(f"{r}: net {path.loc[r, 'test_net_sharpe']:.4f}, turnover {path.loc[r, 'test_turnover']:.4f}, "
              f"cal NMSE {path.loc[r, 'test_nmse_cal']:.4f}")

    print("\n% table: lambda = 0 -> validation-chosen lambda*")
    rows = []
    for m in MODELS:
        for loss in LOSSES:
            v = mean.loc[(m, loss)]
            star = v["val_score"].idxmax()
            a = d[(d.model == m) & (d.loss == loss) & (d.turnover_lambda == 0)].set_index("seed")
            b = d[(d.model == m) & (d.loss == loss) & (d.turnover_lambda == star)].set_index("seed")
            diff = (b["net"] - a["net"]).dropna()
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append(dict(model=m, loss=loss, star=star, to0=v.loc[0, "test_turnover"],
                             to1=v.loc[star, "test_turnover"], nm0=v.loc[0, "test_nmse_cal"],
                             nm1=v.loc[star, "test_nmse_cal"], s0=v.loc[0, "net"],
                             s1=v.loc[star, "net"], ds=diff.mean(), ci=half))
    t = pd.DataFrame(rows)
    for r in t.itertuples():
        print(f"{MODELS[r.model]} & {LOSSES[r.loss]} & {r.star:g} & {r.to0:.3f} & {r.to1:.3f} & "
              f"{r.nm0:.3f} & {r.nm1:.3f} & {r.s0:.2f} & {r.s1:.2f} & "
              f"{'+' if r.ds >= 0 else '$-$'}{abs(r.ds):.2f} $\\pm$ {r.ci:.2f} \\\\")

    print("\n% summaries")
    for m in MODELS:
        s = t[t.model == m]
        print(f"{m}: net Sharpe range over losses at lambda=0 {s.s0.min():.3f}-{s.s0.max():.3f} "
              f"(spread {s.s0.max() - s.s0.min():.3f}); at lambda* {s.s1.min():.3f}-{s.s1.max():.3f} "
              f"(spread {s.s1.max() - s.s1.min():.3f})")
    print(f"mean change: net Sharpe {t.ds.mean():+.3f}, turnover {(t.to1 - t.to0).mean():+.4f}, "
          f"cal NMSE {(t.nm1 - t.nm0).mean():+.4f}")
    at1 = mean.xs(1.0, level="turnover_lambda")
    print("at lambda=1: net", at1["net"].round(3).to_dict())
    lin = mean.loc["linear"]
    print("linear, lambda >= 10: cal NMSE",
          lin[lin.index.get_level_values(1) >= 10]["test_nmse_cal"].round(3).to_dict())
    print("stage 1 closed form near lambda = 10:",
          path[path["lam"].between(9, 14)][["lam", "test_nmse_cal", "test_turnover",
                                             "test_net_sharpe"]].round(4).to_string())
    print("lr by cell:", d.groupby(["model", "loss"])["lr"].mode().to_dict()
          if hasattr(d.groupby(["model", "loss"])["lr"], "mode") else "")

    # gross Sharpe and decision quality at lambda = 0 and lambda*: is the gain only lower costs?
    print("\n% gross Sharpe, volatility, rank correlation, normalized regret: lambda = 0 -> lambda*")
    cols = ["test_sharpe", "test_ann_vol", "test_rank_corr", "test_norm_regret"]
    g = d.groupby(["model", "loss", "turnover_lambda"])[cols].mean()
    out = []
    for r in t.itertuples():
        a, b = g.loc[(r.model, r.loss, 0.0)], g.loc[(r.model, r.loss, r.star)]
        out.append({"model": r.model, "loss": r.loss, **{f"{c[5:]}_0": a[c] for c in cols},
                    **{f"{c[5:]}_star": b[c] for c in cols}})
        print(f"{r.model:6} {r.loss:8} gross Sharpe {a.test_sharpe:.3f} -> {b.test_sharpe:.3f}, "
              f"vol {100 * a.test_ann_vol:.2f} -> {100 * b.test_ann_vol:.2f}%, "
              f"rank {a.test_rank_corr:.3f} -> {b.test_rank_corr:.3f}, "
              f"regret {a.test_norm_regret:.3f} -> {b.test_norm_regret:.3f}")
    o = pd.DataFrame(out)
    for m in MODELS:
        s = o[o.model == m]
        print(f"{m}: spread over losses, lambda=0 -> lambda*: gross Sharpe "
              f"{np.ptp(s.sharpe_0):.3f} -> {np.ptp(s.sharpe_star):.3f}, regret "
              f"{np.ptp(s.norm_regret_0):.3f} -> {np.ptp(s.norm_regret_star):.3f}, rank "
              f"{np.ptp(s.rank_corr_0):.3f} -> {np.ptp(s.rank_corr_star):.3f}")
    print(f"mean change: gross Sharpe {(o.sharpe_star - o.sharpe_0).mean():+.3f}, vol "
          f"{100 * (o.ann_vol_star - o.ann_vol_0).mean():+.2f} pts, regret "
          f"{(o.norm_regret_star - o.norm_regret_0).mean():+.3f}")
    ref = path.loc[["rolling22", "rolling100", "lam=0"]]
    print(ref[["test_sharpe", "test_ann_vol", "test_rank_corr", "test_norm_regret"]].round(4).to_string())


if __name__ == "__main__":
    main()
