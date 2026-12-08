"""Figures and summary tables from a sweep's runs.jsonl.

    python src/plots.py core

Writes figures/<name>/*.png and figures/<name>/summary.md. Error bars and intervals are
90% t-intervals over seeds; loss comparisons are paired by seed (same data, same init).
Baselines are deterministic and run once, so they carry no interval.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOSSES = ["mse", "listmle", "dfl"]
BASELINES = ["trailing", "har", "ols"]
METHODS = LOSSES + BASELINES
LABEL = {"mse": "MSE", "listmle": "ListMLE", "dfl": "Decision-focused",
         "trailing": "Trailing vol", "har": "HAR", "ols": "OLS (100 lags)"}
DFL_NAME = {"bottomk": "SPO+", "minvar": "QP regret"}
RULES = ["bottomk", "minvar"]
# Reference categorical slots 1-3 (validated all-pairs, light mode) for the trained losses;
# baselines are reference marks in secondary ink, told apart by marker shape.
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"mse": "#2a78d6", "listmle": "#eb6834", "dfl": "#1baf7a",
         "trailing": INK_2, "har": INK_2, "ols": INK_2}
MARKER = {"mse": "o", "listmle": "s", "dfl": "^", "trailing": "x", "har": "D", "ols": "P"}
STYLE = {m: ("-" if m in LOSSES else ":") for m in METHODS}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.edgecolor": INK_2,
    "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
    "lines.linewidth": 1.6, "lines.markersize": 5,
})
GROUP = ["rule", "h", "train_frac", "loss"]


def load_runs(name):
    path = ROOT / "results" / name / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return pd.DataFrame(rows).drop(columns=["grid"], errors="ignore")


def ci90(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def summarize(df, col):
    return df.groupby(GROUP)[col].agg(["mean", ci90, "count"]).reset_index()


def paired_vs(df, col, ref="mse"):
    """Per (rule, h, train_frac, loss): mean and 90% CI of (loss - ref) over seeds."""
    piv = df[df.loss.isin(LOSSES)].pivot_table(index=["rule", "h", "train_frac", "seed"],
                                                columns="loss", values=col)
    out = []
    for (rule, h, frac), block in piv.groupby(level=[0, 1, 2]):
        for loss in LOSSES:
            if loss == ref or loss not in block or ref not in block:
                continue
            diff = (block[loss] - block[ref]).dropna()
            out.append({"rule": rule, "h": h, "train_frac": frac, "loss": loss, "n": len(diff),
                        "mean": diff.mean(), "ci90": ci90(diff)})
    return pd.DataFrame(out)


def rule_name(rule, df):
    if rule == "bottomk":
        ks = sorted(df[df.rule == "bottomk"]["k"].dropna().unique())
        return f"Bottom-{int(ks[0])}" if len(ks) == 1 else "Bottom-k"
    return "Minimum variance"


def method_label(m, rule):
    return f"{LABEL[m]} ({DFL_NAME[rule]})" if m == "dfl" else LABEL[m]


def _grid(df):
    rules = [r for r in RULES if r in set(df.rule)]
    hs = sorted(df.h.unique())
    fig, axes = plt.subplots(len(rules), len(hs), figsize=(2.8 * len(hs) + 1.8, 2.5 * len(rules)),
                             squeeze=False, layout="constrained")
    return fig, axes, rules, hs


def _finish(fig, axes, rules, path):
    for i in range(len(rules)):
        axes[i, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_vs_train_size(df, col, ylabel, path):
    """Rows = rules, columns = horizons; one line per method against training days."""
    s = summarize(df, col)
    days = df.groupby(["h", "train_frac"])["n_train_days"].first()
    fig, axes, rules, hs = _grid(df)
    for i, rule in enumerate(rules):
        for j, h in enumerate(hs):
            ax = axes[i, j]
            for m in METHODS:
                b = s[(s.rule == rule) & (s.h == h) & (s.loss == m)].sort_values("train_frac")
                if b.empty:
                    continue
                x = [days[(h, f)] for f in b.train_frac]
                ax.errorbar(x, b["mean"], yerr=b["ci90"], color=COLOR[m], marker=MARKER[m],
                            linestyle=STYLE[m], capsize=2, label=method_label(m, rule))
            ax.set_xscale("log")
            ax.set_title(f"{rule_name(rule, df)}, h = {h}")
            if i == len(rules) - 1:
                ax.set_xlabel("Training decision days")
            if j == 0:
                ax.set_ylabel(ylabel)
    _finish(fig, axes, rules, path)


def fig_scatter(df, xcol, ycol, xlabel, ylabel, path, rules_only=None, logx=False):
    """Each run is a point, by rule and horizon."""
    fig, axes, rules, hs = _grid(df if rules_only is None else df[df.rule.isin(rules_only)])
    for i, rule in enumerate(rules):
        for j, h in enumerate(hs):
            ax = axes[i, j]
            b = df[(df.rule == rule) & (df.h == h)]
            for m in METHODS:
                p = b[b.loss == m]
                if p.empty:
                    continue
                ax.scatter(p[xcol], p[ycol], s=36, color=COLOR[m], marker=MARKER[m],
                           edgecolors="white" if m in LOSSES else None, linewidths=0.6,
                           label=method_label(m, rule), alpha=0.9)
            if logx:
                ax.set_xscale("log")
            ax.set_title(f"{rule_name(rule, df)}, h = {h}")
            if i == len(rules) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
    _finish(fig, axes, rules, path)


def fig_minvar_calibration(df, path):
    """Min-var, full training set: normalized regret raw (gamma = 1, hollow) and calibrated
    (gamma chosen on validation, filled), one row per method."""
    m = df[(df.rule == "minvar") & (df.train_frac == df.train_frac.max())]
    if m.empty or "test_cal_norm_regret" not in m:
        return
    raw, cal = summarize(m, "test_norm_regret"), summarize(m, "test_cal_norm_regret")
    hs = sorted(m.h.unique())
    meths = [x for x in METHODS if x in set(m.loss)]
    fig, axes = plt.subplots(1, len(hs), figsize=(2.8 * len(hs) + 1.6, 0.35 * len(meths) + 1.2),
                             sharey=True, squeeze=False, layout="constrained")
    for j, h in enumerate(hs):
        ax = axes[0, j]
        for y, meth in enumerate(meths):
            r = raw[(raw.h == h) & (raw.loss == meth)]["mean"]
            c = cal[(cal.h == h) & (cal.loss == meth)]["mean"]
            if r.empty:
                continue
            ax.plot([r.iloc[0], c.iloc[0]], [y, y], color=COLOR[meth], linewidth=1.2)
            ax.scatter(r.iloc[0], y, s=40, marker="o", facecolors="white", edgecolors=COLOR[meth],
                       linewidths=1.4, zorder=3)
            ax.scatter(c.iloc[0], y, s=40, marker="o", color=COLOR[meth], zorder=3)
        ax.set_yticks(range(len(meths)), [method_label(x, "minvar") for x in meths])
        ax.invert_yaxis()
        ax.set_title(f"Minimum variance, h = {h}")
        ax.set_xlabel("Normalized regret")
    # legend keys in neutral ink: fill encodes raw vs calibrated for every method
    ax = axes[0, -1]
    ax.scatter([], [], s=40, facecolors="white", edgecolors=INK_2, linewidths=1.4, label="raw (γ = 1)")
    ax.scatter([], [], s=40, color=INK_2, label="calibrated")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _cell(s, rule, h, frac, m, scale=1.0, fmt="{:.3f}"):
    r = s[(s.rule == rule) & (s.h == h) & (s.train_frac == frac) & (s.loss == m)]
    if r.empty:
        return ""
    mean, ci = scale * r["mean"].iloc[0], scale * r["ci90"].iloc[0]
    return fmt.format(mean) + ("" if np.isnan(ci) else " ± " + fmt.format(ci))


def summary_md(df):
    lines = ["# Summary", "", f"{len(df)} runs; seeds {sorted(int(x) for x in df.seed.unique())}.", "",
             "Test metrics, mean ± 90% CI over seeds. Regret: normalized (0 = oracle, 1 = no "
             "forecast). Turnover: one-way per rebalance. Volatility: annualized realized "
             "portfolio volatility, %.", ""]
    cols = [("test_norm_regret", "norm. regret", 1, "{:.3f}"), ("test_nmse", "NMSE", 1, "{:.3f}"),
            ("test_rank_corr", "rank corr.", 1, "{:.3f}"), ("test_turnover", "turnover", 1, "{:.3f}"),
            ("test_ann_vol", "vol %", 100, "{:.2f}")]
    sums = {c: summarize(df, c) for c, *_ in cols if c in df}
    for rule in RULES:
        dr = df[df.rule == rule]
        if dr.empty:
            continue
        lines += [f"## {rule_name(rule, df)}", ""]
        for (h, frac), _ in dr.groupby(["h", "train_frac"]):
            n_days = int(dr[(dr.h == h) & (dr.train_frac == frac)]["n_train_days"].iloc[0])
            lines += [f"### h = {h}, training share {frac:g} ({n_days} days)", "",
                      "| method | " + " | ".join(name for c, name, *_ in cols if c in sums) + " |",
                      "|---|" + "---|" * len(sums)]
            for m in METHODS:
                cells = [_cell(sums[c], rule, h, frac, m, sc, fmt) for c, _, sc, fmt in cols if c in sums]
                if any(cells):
                    lines.append(f"| {method_label(m, rule)} | " + " | ".join(cells) + " |")
            lines.append("")
    for col, name in (("test_norm_regret", "normalized regret"), ("test_turnover", "turnover")):
        lines += [f"## Paired difference in test {name} vs MSE (negative = lower than MSE)", "",
                  "| rule | h | training share | loss | mean | 90% CI | 0 excluded? |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in paired_vs(df, col).iterrows():
            sig = "yes" if abs(r["mean"]) > r["ci90"] else ""
            lines.append(f"| {r.rule} | {r.h} | {r.train_frac:g} | {method_label(r.loss, r.rule)} | "
                         f"{r['mean']:+.4f} | ±{r['ci90']:.4f} | {sig} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    args = ap.parse_args()
    df = load_runs(args.name)
    out = ROOT / "figures" / args.name
    out.mkdir(parents=True, exist_ok=True)
    fig_vs_train_size(df, "test_norm_regret", "Normalized regret", out / "regret_vs_train_size.png")
    fig_vs_train_size(df, "test_turnover", "Turnover per rebalance", out / "turnover_vs_train_size.png")
    fig_scatter(df, "test_nmse", "test_norm_regret", "Test NMSE (log variance)",
                "Normalized regret", out / "nmse_vs_regret.png")
    fig_scatter(df, "test_turnover", "test_norm_regret", "Turnover per rebalance",
                "Normalized regret", out / "turnover_vs_regret.png")
    if "test_local_mse" in df:
        fig_scatter(df, "test_local_mse", "test_norm_regret", "MSE near the cutoff",
                    "Normalized regret", out / "cutoff_vs_regret.png", rules_only=["bottomk"])
    fig_minvar_calibration(df, out / "minvar_calibration.png")
    (out / "summary.md").write_text(summary_md(df))
    print(f"wrote figures and summary to {out}")


if __name__ == "__main__":
    main()
