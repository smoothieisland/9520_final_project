"""Figures and summary tables from a sweep's runs.jsonl.

    python src/plots.py pilot

Writes figures/<name>/*.png and figures/<name>/summary.md. Error bars and intervals are
90% t-intervals over seeds; loss comparisons are paired by seed (same data, same init).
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
LABEL = {"mse": "MSE", "listmle": "ListMLE", "dfl": "Decision-focused"}
DFL_NAME = {"topk": "SPO+", "mvo": "QP regret"}
RULE_NAME = {"topk": "Top-5", "mvo": "MVO (λ = 10)"}
# Reference categorical slots 1-3 (validated all-pairs, light mode).
COLOR = {"mse": "#2a78d6", "listmle": "#eb6834", "dfl": "#1baf7a"}
MARKER = {"mse": "o", "listmle": "s", "dfl": "^"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.edgecolor": INK_2,
    "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
    "lines.linewidth": 1.6, "lines.markersize": 5,
})


def load_runs(name):
    path = ROOT / "results" / name / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return pd.DataFrame(rows).drop(columns=["grid"])


def ci90(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def summarize(df, col):
    g = df.groupby(["rule", "snr", "T", "loss"])[col]
    return g.agg(["mean", ci90, "count"]).reset_index()


def paired_vs(df, col, ref="mse"):
    """Per (rule, snr, T, loss): mean and 90% CI of (loss - ref) over seeds."""
    piv = df.pivot_table(index=["rule", "snr", "T", "seed"], columns="loss", values=col)
    out = []
    for (rule, snr, T), block in piv.groupby(level=[0, 1, 2]):
        for loss in LOSSES:
            if loss == ref or loss not in block:
                continue
            diff = (block[loss] - block[ref]).dropna()
            out.append({"rule": rule, "snr": snr, "T": T, "loss": loss, "n": len(diff),
                        "mean": diff.mean(), "ci90": ci90(diff)})
    return pd.DataFrame(out)


def _legend_labels(rule):
    return {l: (f"{LABEL[l]} ({DFL_NAME[rule]})" if l == "dfl" else LABEL[l]) for l in LOSSES}


def fig_regret_curves(df, x, panels, col, ylabel, path, logy=True):
    """Rows = rules, columns = values of `panels`; one line per loss against `x`."""
    s = summarize(df, col)
    rules = [r for r in ("topk", "mvo") if r in set(df.rule)]
    pvals = sorted(df[panels].unique())
    fig, axes = plt.subplots(len(rules), len(pvals), figsize=(2.3 * len(pvals), 2.2 * len(rules)),
                             sharex=True, sharey=True, squeeze=False)
    for i, rule in enumerate(rules):
        for j, pv in enumerate(pvals):
            ax = axes[i, j]
            for loss in LOSSES:
                b = s[(s.rule == rule) & (s[panels] == pv) & (s.loss == loss)].sort_values(x)
                if b.empty:
                    continue
                ax.errorbar(b[x], b["mean"], yerr=b["ci90"], color=COLOR[loss], marker=MARKER[loss],
                            capsize=2, label=_legend_labels(rule)[loss])
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_title(f"{RULE_NAME[rule]}, {panels} = {pv:g}")
            if i == len(rules) - 1:
                ax.set_xlabel({"snr": "SNR (cross-sectional)", "T": "Training months T"}[x])
            if j == 0:
                ax.set_ylabel(ylabel)
        axes[i, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_mse_vs_regret(df, path):
    """Each run is a point: prediction error (x) against decision error (y), by rule."""
    rules = [r for r in ("topk", "mvo") if r in set(df.rule)]
    snrs = sorted(df.snr.unique())
    fig, axes = plt.subplots(len(rules), len(snrs), figsize=(2.3 * len(snrs), 2.3 * len(rules)),
                             squeeze=False)
    for i, rule in enumerate(rules):
        for j, snr in enumerate(snrs):
            ax = axes[i, j]
            b = df[(df.rule == rule) & (df.snr == snr)]
            for loss in LOSSES:
                p = b[b.loss == loss]
                ax.scatter(p["test_cs_mse"] / p["test_oracle_edge"] ** 2, p["test_norm_regret"],
                           s=16, color=COLOR[loss], marker=MARKER[loss], edgecolors="white",
                           linewidths=0.6, label=_legend_labels(rule)[loss], alpha=0.9)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{RULE_NAME[rule]}, SNR = {snr:g}")
            if i == len(rules) - 1:
                ax.set_xlabel("cs-MSE / oracle edge²")
            if j == 0:
                ax.set_ylabel("Normalized regret")
        axes[i, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_mvo_calibration(df, path):
    """MVO: normalized regret raw (a = 1) vs calibrated (a chosen on validation)."""
    m = df[df.rule == "mvo"]
    if m.empty:
        return
    raw, cal = summarize(m, "test_norm_regret"), summarize(m, "test_cal_norm_regret")
    Ts = sorted(m["T"].unique())
    fig, axes = plt.subplots(1, len(Ts), figsize=(2.6 * len(Ts), 2.4), sharey=True, squeeze=False)
    for j, T in enumerate(Ts):
        ax = axes[0, j]
        for loss in LOSSES:
            for s, ls, suffix in ((raw, "-", "raw"), (cal, "--", "calibrated")):
                b = s[(s["T"] == T) & (s.loss == loss)].sort_values("snr")
                ax.plot(b.snr, b["mean"], ls, color=COLOR[loss], marker=MARKER[loss],
                        label=f"{_legend_labels('mvo')[loss]}, {suffix}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"MVO, T = {T}")
        ax.set_xlabel("SNR (cross-sectional)")
        if j == 0:
            ax.set_ylabel("Normalized regret")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def summary_md(df):
    lines = ["# Summary", "",
             f"{len(df)} runs; seeds {sorted(df.seed.unique())}.", "",
             "## Test regret (bp/month), mean ± 90% CI over seeds", ""]
    s = summarize(df, "test_regret")
    edge = df.groupby(["rule", "snr"])["test_oracle_edge"].mean()
    for rule in ("topk", "mvo"):
        sr = s[s.rule == rule]
        if sr.empty:
            continue
        lines += [f"### {RULE_NAME[rule]}", "",
                  "| SNR | oracle edge | T | " + " | ".join(_legend_labels(rule)[l] for l in LOSSES) + " |",
                  "|---|---|---|" + "---|" * len(LOSSES)]
        for (snr, T), b in sr.groupby(["snr", "T"]):
            cells = []
            for loss in LOSSES:
                r = b[b.loss == loss]
                cells.append(f"{1e4 * r['mean'].iloc[0]:.1f} ± {1e4 * r['ci90'].iloc[0]:.1f}" if len(r) else "")
            lines.append(f"| {snr:g} | {1e4 * edge[(rule, snr)]:.0f} | {T} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Paired difference in test regret vs MSE (bp/month; negative = better than MSE)", "",
              "| rule | SNR | T | loss | mean | 90% CI | 0 excluded? |", "|---|---|---|---|---|---|---|"]
    for _, r in paired_vs(df, "test_regret").iterrows():
        sig = "yes" if abs(r["mean"]) > r["ci90"] else ""
        lines.append(f"| {r.rule} | {r.snr:g} | {r['T']} | {LABEL[r.loss]} | {1e4 * r['mean']:+.2f} | "
                     f"±{1e4 * r['ci90']:.2f} | {sig} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    args = ap.parse_args()
    df = load_runs(args.name)
    out = ROOT / "figures" / args.name
    out.mkdir(parents=True, exist_ok=True)
    fig_regret_curves(df, "snr", "T", "test_norm_regret", "Normalized regret", out / "regret_vs_snr.png")
    fig_regret_curves(df, "T", "snr", "test_norm_regret", "Normalized regret", out / "regret_vs_T.png")
    fig_mse_vs_regret(df, out / "mse_vs_regret.png")
    fig_mvo_calibration(df, out / "mvo_calibration.png")
    (out / "summary.md").write_text(summary_md(df))
    print(f"wrote figures and summary to {out}")


if __name__ == "__main__":
    main()
