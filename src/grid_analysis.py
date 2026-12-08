"""Tables and figures for the main grid (checkpoint.tex).

    python src/grid_analysis.py grid

Reads results/<name>/{tune,seeds}.jsonl and the saved test forecasts, and writes
  figures/<name>/*.pdf, *.png       figures
  results/<name>/tables/*.tex       LaTeX tables, \\input by checkpoint.tex
  results/<name>/summary.md         the same numbers in plain text
A cell is (model, optimizer, loss). Its first-seed run is the tuning run with the lowest
validation loss; the other seeds refit that grid point with a different initialization and
minibatch order. Baselines are deterministic and run once.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

from grid_sweep import select

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FACTORS = ["model", "optimizer", "loss"]
MODELS = ["linear", "mlp", "cnn", "lstm"]
OPTIMIZERS = ["sgd", "sgdm", "adamw", "muon"]
LOSSES = ["mse", "qlike", "pairwise", "dfl"]
BASELINES = ["ols", "har", "trailing"]
LABEL = {"linear": "Linear", "mlp": "MLP", "cnn": "CNN", "lstm": "LSTM", "sgd": "SGD", "sgdm": "SGD+mom.", "adamw": "AdamW",
         "muon": "Muon", "mse": "MSE", "qlike": "QLIKE", "pairwise": "Pairwise", "dfl": "SPO+",
         "ols": "OLS (closed form)", "har": "HAR", "trailing": "Trailing 22-day"}
METRICS = {  # key -> (label, decimals)
    "test_nmse": ("NMSE", 3), "test_nmse_cal": ("NMSE (cal.)", 3),
    "test_rank_corr": ("Rank corr.", 3), "test_norm_regret": ("Norm. regret", 3),
    "test_turnover": ("Turnover", 3), "test_ann_vol": ("Ann. vol.", 4),
    "test_sharpe": ("Sharpe", 2), "test_net_sharpe": ("Net Sharpe", 2),
}
SOURCES = ["model", "optimizer", "loss", "model:optimizer", "model:loss", "optimizer:loss",
           "model:optimizer:loss", "seed (residual)"]

# Reference categorical slots 1-4 in fixed order, one per loss; optimizers by marker shape.
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"mse": "#2a78d6", "qlike": "#eb6834", "pairwise": "#1baf7a", "dfl": "#eda100"}
MARKER = {"sgd": "o", "sgdm": "s", "adamw": "^", "muon": "D"}
BASE_MARKER = {"ols": "P", "har": "X", "trailing": "*"}
OFF_SCALE = ("trailing",)  # far from every learned run; listed in a note instead of plotted
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.edgecolor": INK_2,
    "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
    "lines.linewidth": 1.6, "lines.markersize": 6,
})


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def load(name):
    """(final runs, baselines, tuning runs) as DataFrames."""
    d = ROOT / "results" / name
    tune = pd.DataFrame(read(d / "tune.jsonl"))
    seeds = pd.DataFrame(read(d / "seeds.jsonl"))
    for df in (tune, seeds):
        if "status" not in df:
            df["status"] = "ok"
        df["status"] = df["status"].fillna("ok")
    base = tune[tune["loss"].isin(BASELINES)].copy()
    learned = tune[~tune["loss"].isin(BASELINES)]
    # the sweep's rule: best seed-0 point among those that trained at every seed
    picked = select(read(d / "tune.jsonl"), read(d / "seeds.jsonl"))
    keys = pd.DataFrame([{k: r[k] for k in FACTORS + ["lr", "weight_decay"]} for r in picked.values()])
    chosen = learned[learned["status"] == "ok"].merge(keys, on=FACTORS + ["lr", "weight_decay"])
    # keep only refits of each cell's current choice (a widened grid can change it)
    hp = chosen[FACTORS + ["lr", "weight_decay"]]
    if len(seeds):
        seeds = seeds[seeds["status"] == "ok"].merge(hp, on=FACTORS + ["lr", "weight_decay"])
    final = pd.concat([chosen, seeds], ignore_index=True)
    for df in (final, base):
        df["test_net_sharpe"] = df["test_net_ann_return"] / df["test_ann_vol"]
    return final, base, learned


def anova_shares(df, metric, sources=SOURCES):
    """Sequential (type I) sums of squares for model, optimizer, loss and their
    interactions, as shares of the total; the residual is seed-to-seed variation within a
    cell. In a balanced grid the order of terms does not matter."""
    y = df[metric].to_numpy(float)
    y = y - y.mean()
    total = (y ** 2).sum()
    terms = [s.split(":") for s in sources[:-1]]
    X = [np.ones((len(y), 1))]
    rss_prev, out = total, {}
    for t in terms:
        X.append(pd.get_dummies(df[t].astype(str).agg("|".join, axis=1)).to_numpy(float))
        A = np.hstack(X)
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        rss = (resid ** 2).sum()
        out[":".join(t)] = (rss_prev - rss) / total
        rss_prev = rss
    out["seed (residual)"] = rss_prev / total
    return out


def disagreement(final, base, forecast_dir, k):
    """Mean daily disagreement between every pair of runs' test forecasts:
    names = share of the k held names that differ, rank = 1 - Spearman correlation."""
    runs = pd.concat([final, base], ignore_index=True)
    F = np.stack([np.load(forecast_dir / f, mmap_mode="r") for f in runs["forecast_file"]])
    n_runs, n_days, _ = F.shape
    names = np.zeros((n_runs, n_runs))
    rank = np.zeros((n_runs, n_runs))
    for d in range(n_days):
        X = np.asarray(F[:, d, :], dtype=np.float64)
        ok = ~np.isnan(X[0])
        X = X[:, ok]
        held = np.zeros_like(X)
        np.put_along_axis(held, np.argpartition(X, k, axis=1)[:, :k], 1.0, axis=1)
        names += 1 - held @ held.T / k
        r = X.argsort(1).argsort(1).astype(float)
        r -= r.mean(1, keepdims=True)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        rank += 1 - r @ r.T
    return runs, names / n_days, rank / n_days


def pair_table(runs, names, rank):
    """Disagreement by which factor differs between two learned runs (all else equal)."""
    rows = []
    learned = runs.index[runs["loss"].isin(LOSSES)]
    keys = FACTORS + ["seed"]
    for i, j in itertools.combinations(learned, 2):
        diff = [f for f in keys if runs.at[i, f] != runs.at[j, f]]
        if len(diff) == 1:
            rows.append({"differs": diff[0], "names": names[i, j], "rank": rank[i, j],
                         "turnover_gap": abs(runs.at[i, "test_turnover"] - runs.at[j, "test_turnover"])})
    t = pd.DataFrame(rows).groupby("differs").agg(
        pairs=("names", "size"), names=("names", "mean"), names_sd=("names", "std"),
        rank=("rank", "mean"), turnover_gap=("turnover_gap", "mean"))
    return t.reindex(["seed", "optimizer", "loss", "model"])


def md_table(df, index=True, dec=4):
    """Markdown table without the optional tabulate dependency."""
    df = df.reset_index() if index else df
    cell = lambda v: (f"{v:.{dec}f}" if isinstance(v, (float, np.floating)) and pd.notna(v)  # noqa: E731
                      else ("" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)))
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


PAIRED = ["test_nmse_cal", "test_rank_corr", "test_norm_regret", "test_turnover",
          "test_ann_vol", "test_sharpe", "test_net_sharpe"]


def paired_vs(final, base_loss="mse", by="loss", levels=LOSSES):
    """Mean difference (level - base) over runs matched on every other factor and the seed,
    with a 95% t-interval; rows = levels, columns = metrics."""
    from scipy import stats
    others = [f for f in FACTORS + ["seed"] if f != by]
    ref = final[final[by] == base_loss].set_index(others)[PAIRED]
    out = {}
    for lv in levels:
        if lv == base_loss:
            continue
        d = (final[final[by] == lv].set_index(others)[PAIRED] - ref).dropna()
        n = len(d)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        out[lv] = {**{m: d[m].mean() for m in PAIRED}, **{m + "_ci": half[m] for m in PAIRED},
                   "pairs": n}
    return pd.DataFrame(out).T


def write_paired_tex(t, path, label):
    lines = [r"\begin{tabular}{lr" + "r" * len(PAIRED) + "}", r"\toprule",
             label + " & Pairs & " + " & ".join(METRICS[m][0] for m in PAIRED) + r" \\", r"\midrule"]
    for lv, r in t.iterrows():
        cells = []
        for m in PAIRED:
            dec = METRICS[m][1] + (1 if m != "test_sharpe" and m != "test_net_sharpe" else 0)
            cells.append(f"${r[m]:+.{dec}f}$" + r"{\tiny$\pm$" + f"{r[m + '_ci']:.{dec}f}" + "}")
        lines.append(f"{LABEL[lv]} & {int(r['pairs'])} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def fmt(x, dec):
    return "--" if pd.isna(x) else f"{x:.{dec}f}"


def cell_table(final, base):
    g = final.groupby(FACTORS)
    mean, sd, n = g[list(METRICS)].mean(), g[list(METRICS)].std(), g.size()
    lr = g[["lr", "weight_decay"]].first()
    rows = []
    for c in itertools.product(MODELS, OPTIMIZERS, LOSSES):
        if c not in mean.index:
            continue
        rows.append({"model": c[0], "optimizer": c[1], "loss": c[2], "n": n[c],
                     "lr": lr.loc[c, "lr"], "wd": lr.loc[c, "weight_decay"],
                     **{m: mean.loc[c, m] for m in METRICS},
                     **{m + "_sd": sd.loc[c, m] for m in METRICS}})
    for _, r in base.iterrows():
        rows.append({"model": "--", "optimizer": "--", "loss": r["loss"], "n": 1,
                     **{m: r[m] for m in METRICS}})
    return pd.DataFrame(rows)


def fallback_cells(learned, final):
    """Cells whose chosen point is not their best seed-0 point (see grid_sweep.select)."""
    ok = learned[learned["status"] == "ok"]
    best = ok.loc[ok.groupby(FACTORS)["val_loss"].idxmin()].set_index(FACTORS)[["lr", "weight_decay"]]
    chosen = final[final["seed"] == final["seed"].min()].set_index(FACTORS)[["lr", "weight_decay"]]
    diff = (best != chosen.reindex(best.index)).any(axis=1)
    return set(diff[diff].index)


def write_cell_tex(t, path, fallback=()):
    cols = ["test_nmse", "test_nmse_cal", "test_rank_corr", "test_norm_regret",
            "test_turnover", "test_ann_vol", "test_sharpe"]
    lines = [r"\begin{tabular}{lllr" + "r" * len(cols) + "}", r"\toprule",
             "Model & Optimizer & Loss & lr & " + " & ".join(METRICS[c][0] for c in cols) + r" \\",
             r"\midrule"]
    prev = None
    for _, r in t.iterrows():
        if prev is not None and r["model"] != prev:
            lines.append(r"\midrule")
        prev = r["model"]
        vals = []
        for c in cols:
            v = fmt(r[c], METRICS[c][1])
            if c in ("test_nmse_cal", "test_turnover") and pd.notna(r.get(c + "_sd")):
                v += r"\,{\tiny(" + fmt(r[c + "_sd"], METRICS[c][1]).lstrip("0") + ")}"
            vals.append(v)
        lr = "--" if pd.isna(r.get("lr")) else f"{r['lr']:g}"
        mark = r"$^\dagger$" if (r["model"], r["optimizer"], r["loss"]) in fallback else ""
        lines.append(" & ".join([LABEL.get(r["model"], r["model"]), LABEL.get(r["optimizer"], r["optimizer"]),
                                 LABEL[r["loss"]] + mark, lr] + vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_anova_tex(shares, path):
    short = {"model": "M", "optimizer": "O", "loss": "L", "model:optimizer": "M$\\times$O",
             "model:loss": "M$\\times$L", "optimizer:loss": "O$\\times$L",
             "model:optimizer:loss": "M$\\times$O$\\times$L", "seed (residual)": "Seed"}
    lines = [r"\begin{tabular}{l" + "r" * len(SOURCES) + "}", r"\toprule",
             "Metric & " + " & ".join(short[s] for s in SOURCES) + r" \\", r"\midrule"]
    for m, sh in shares.items():
        lines.append(METRICS[m][0] + " & " + " & ".join(f"{100 * sh[s]:.0f}" for s in SOURCES) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_within_tex(t, path):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Loss & Metric & Range of cell means & Seed s.d. & M & O & M$\times$O & Seed \\",
             r"\midrule"]
    prev = None
    for _, r in t.iterrows():
        if prev is not None and r["loss"] != prev:
            lines.append(r"\midrule")
        dec = 4 if r["metric"] == "Ann. vol." else 3
        lines.append(f"{r['loss'] if r['loss'] != prev else ''} & {r['metric']} & {r['range']:.{dec}f} & "
                     f"{r['seed_sd']:.{dec}f} & " + " & ".join(
                         f"{r[k]:.0f}" for k in ["model", "optimizer", "model:optimizer", "seed (residual)"])
                     + r" \\")
        prev = r["loss"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_pairs_tex(t, path):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Runs differ in & Pairs & Names not shared & $1-\rho$ (forecasts) & $|\Delta$ turnover$|$ \\",
             r"\midrule"]
    for f, r in t.iterrows():
        if pd.isna(r["pairs"]):
            continue
        lines.append(f"{f.capitalize()} only & {int(r['pairs'])} & {r['names']:.3f} & {r['rank']:.3f} & "
                     f"{r['turnover_gap']:.3f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def _legend_handles():
    from matplotlib.lines import Line2D
    loss_h = [Line2D([], [], color=COLOR[l], marker="o", ls="", label=LABEL[l]) for l in LOSSES]
    opt_h = [Line2D([], [], color=INK_2, marker=MARKER[o], ls="", mfc="none", label=LABEL[o])
             for o in OPTIMIZERS]
    base_h = [Line2D([], [], color=INK, marker=BASE_MARKER[b], mfc="none", ls="", label=LABEL[b])
              for b in BASELINES if b not in OFF_SCALE]
    return loss_h, opt_h, base_h


def scatter_by_cell(final, base, x, y, xlabel, ylabel, path):
    """One panel per model: cell means (x, y) with seed standard deviations as crossbars."""
    g = final.groupby(FACTORS)[[x, y]]
    mean, sd = g.mean(), g.std()
    models = [m for m in MODELS if m in set(final["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.3), sharex=True,
                             sharey=True, layout="constrained", squeeze=False)
    for ax, model in zip(axes[0], models):
        for (m, o, l), r in mean.iterrows():
            if m != model:
                continue
            e = sd.loc[(m, o, l)]
            ax.errorbar(r[x], r[y], xerr=e[x], yerr=e[y], color=COLOR[l], marker=MARKER[o],
                        mfc=COLOR[l], mec="white", mew=0.8, ms=7, elinewidth=0.8, capsize=0)
        off = []
        for _, b in base.iterrows():
            if b["loss"] in OFF_SCALE:
                off.append(f"{LABEL[b['loss']]}: ({b[x]:.3f}, {b[y]:.3f})")
                continue
            ax.plot(b[x], b[y], marker=BASE_MARKER[b["loss"]], color=INK, mfc="none", mew=1.4,
                    ls="", ms=9, zorder=5)
        if off:
            ax.set_title("off scale: " + "; ".join(off), loc="right", fontsize=7, color=INK_2)
        ax.set_title(LABEL[model], loc="left", color=INK)
        ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel(ylabel)
    loss_h, opt_h, base_h = _legend_handles()
    fig.legend(handles=loss_h + opt_h + base_h, loc="outside right center", fontsize=8)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def shares_figure(shares, path):
    """Stacked horizontal bars: share of each metric's variance by source."""
    groups = {"Model": ["model"], "Optimizer": ["optimizer"], "Loss": ["loss"],
              "Interactions": ["model:optimizer", "model:loss", "optimizer:loss", "model:optimizer:loss"],
              "Seed": ["seed (residual)"]}
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#8d8b85", "#c9c7c0"]
    metrics = list(shares)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(metrics) + 1.0), layout="constrained")
    left = np.zeros(len(metrics))
    for (gname, srcs), c in zip(groups.items(), colors):
        v = np.array([sum(shares[m][s] for s in srcs) for m in metrics])
        ax.barh(range(len(metrics)), v, left=left, color=c, edgecolor="white", linewidth=1.5,
                height=0.62, label=gname)
        for i, (l0, vi) in enumerate(zip(left, v)):
            if vi > 0.08:
                ax.text(l0 + vi / 2, i, f"{100 * vi:.0f}", ha="center", va="center", fontsize=7.5,
                        color=INK)
        left += v
    ax.set_yticks(range(len(metrics)), [METRICS[m][0] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6), [f"{int(100 * t)}%" for t in np.linspace(0, 1, 6)])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of variance across runs")
    fig.legend(ncols=5, loc="outside upper center", fontsize=8)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def tuning_figure(learned, model, path):
    """Validation loss (relative to the cell's best) against learning rate, per loss."""
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.6), layout="constrained")
    for ax, loss in zip(axes, LOSSES):
        sub = learned[(learned["model"] == model) & (learned["loss"] == loss)]
        ok = sub[sub["status"] == "ok"]
        best = ok["val_loss"].min()
        for o in OPTIMIZERS:
            s = ok[ok["optimizer"] == o].groupby("lr")["val_loss"].min()
            ax.plot(s.index, s.to_numpy() / best, marker=MARKER[o], color=INK_2, mfc="white",
                    ms=5, lw=1.0, label=LABEL[o])
            div = sub[(sub["optimizer"] == o) & (sub["status"] == "diverged")]["lr"].unique()
            ax.plot(div, np.full(len(div), 0.97), marker=MARKER[o], color="#e34948", mfc="none",
                    ms=5, ls="", transform=ax.get_xaxis_transform(), clip_on=False,
                    label="diverged" if o == OPTIMIZERS[0] else None)
        ax.set_xscale("log")
        ax.set_title(LABEL[loss], loc="left", color=INK)
        ax.set_xlabel("learning rate")
    axes[0].set_ylabel("val. loss / best in panel")
    axes[0].legend(fontsize=7)
    fig.suptitle("Diverged runs are drawn in red at the top edge, with their optimizer's marker",
                 fontsize=7.5, color=INK_2, x=0.01, ha="left")
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def tuning_table(learned, cfg, final):
    first = final[final["seed"] == final["seed"].min()].set_index(FACTORS)
    rows = []
    for c, sub in learned.groupby(FACTORS):
        best = first.loc[c] if c in first.index else None
        grid = cfg["lr_grid"][c[1]]
        rows.append({"model": c[0], "optimizer": c[1], "loss": c[2], "points": len(sub),
                     "diverged": int((sub["status"] == "diverged").sum()),
                     "best_val_loss": sub.loc[sub["status"] == "ok", "val_loss"].min(),
                     "chosen_val_loss": None if best is None else best["val_loss"],
                     "errors": int((sub["status"] == "error").sum()),
                     "lr": None if best is None else best["lr"],
                     "wd": None if best is None else best["weight_decay"],
                     "edge": None if best is None else best["lr"] in (min(grid), max(grid)),
                     "best_epoch": None if best is None else best["best_epoch"],
                     "epochs_run": None if best is None else best["epochs_run"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="grid")
    ap.add_argument("--no-disagreement", action="store_true")
    args = ap.parse_args()
    res = ROOT / "results" / args.name
    fig_dir, tab_dir = ROOT / "figures" / args.name, res / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((res / "config.json").read_text())
    final, base, learned = load(args.name)
    md = [f"# Main grid: {args.name}", "",
          f"{len(final)} final runs in {final.groupby(FACTORS).ngroups} cells; "
          f"{len(learned)} tuning runs; seeds per cell: "
          f"{final.groupby(FACTORS).size().value_counts().to_dict()}", ""]

    tt = tuning_table(learned, cfg, final)
    md += ["## Tuning", "", md_table(tt, index=False), ""]

    ct = cell_table(final, base)
    write_cell_tex(ct, tab_dir / "cells.tex", fallback_cells(learned, final))

    # attribution on the cells that trained at their tuned step size; a cell that had to
    # fall back (every better point diverged at some seed) is a training failure, reported
    # on its own, and would otherwise dominate the variance of every metric
    fb = fallback_cells(learned, final)
    md += [f"Fallback cells (excluded from the attribution below): {sorted(fb)}", ""]
    full = final
    shares_all = {m: anova_shares(full, m) for m in METRICS}
    write_anova_tex(shares_all, tab_dir / "anova_all_cells.tex")
    md += ["## Variance shares, all cells (%)", "", md_table(pd.DataFrame(shares_all).T.mul(100), dec=1), ""]
    final = final[~final[FACTORS].apply(tuple, axis=1).isin(fb)]
    show = ct[["model", "optimizer", "loss", "n", "lr"] + list(METRICS)]
    md += ["## Cell means over seeds", "", md_table(show, index=False), ""]
    paper = [c for c in final.columns if c.startswith("test_paper_q1_")]
    if paper:  # finNN_code's portfolio: equal-weight bottom quintile, turnover without drift
        both = pd.concat([final.groupby(FACTORS)[paper].mean().reset_index(),
                          base[["loss"] + paper]], ignore_index=True)
        both.columns = [c.replace("test_paper_q1_", "") for c in both.columns]
        md += ["## The paper's bottom-quintile portfolio (cell means over seeds)", "",
               md_table(both, index=False), ""]

    balanced = final.groupby(FACTORS).size()
    shares = {m: anova_shares(final, m) for m in METRICS}
    write_anova_tex(shares, tab_dir / "anova.tex")
    shares_figure(shares, fig_dir / "variance_shares")
    md += ["## Variance shares (%)", "",
           md_table(pd.DataFrame(shares).T.mul(100), dec=1), "",
           f"Balanced: {balanced.nunique() == 1} (runs per cell {sorted(balanced.unique())})", ""]

    # the same decomposition within the losses that score the level (MSE, QLIKE)
    lvl = final[final["loss"].isin(["mse", "qlike"])]
    shares_lvl = {m: anova_shares(lvl, m) for m in METRICS}
    write_anova_tex(shares_lvl, tab_dir / "anova_level_losses.tex")
    md += ["## Variance shares within MSE and QLIKE (%)", "",
           md_table(pd.DataFrame(shares_lvl).T.mul(100), dec=1), ""]

    pl = paired_vs(final)
    write_paired_tex(pl, tab_dir / "paired_loss.tex", "vs.\\ MSE")
    po = paired_vs(final, "adamw", "optimizer", OPTIMIZERS)
    write_paired_tex(po, tab_dir / "paired_optimizer.tex", "vs.\\ AdamW")
    pm = paired_vs(final, "linear", "model", MODELS)
    md += ["## Paired differences vs MSE (same model, optimizer, seed)", "", md_table(pl), "",
           "## Paired differences vs AdamW (same model, loss, seed)", "", md_table(po), "",
           "## Paired differences MLP - linear (same optimizer, loss, seed)", "", md_table(pm), ""]

    # within one loss (the paper's setting is MSE): model, optimizer, interaction, seed
    within = ["model", "optimizer", "model:optimizer", "seed (residual)"]
    rows = []
    for loss in LOSSES:
        sub = final[final["loss"] == loss]
        for m in ("test_nmse_cal", "test_norm_regret", "test_turnover", "test_ann_vol"):
            sh = anova_shares(sub, m, within)
            rows.append({"loss": LABEL[loss], "metric": METRICS[m][0],
                         "range": sub.groupby(["model", "optimizer"])[m].mean().agg(np.ptp),
                         "seed_sd": sub.groupby(["model", "optimizer"])[m].std().mean(),
                         **{k: 100 * v for k, v in sh.items()}})
    wl = pd.DataFrame(rows)
    write_within_tex(wl, tab_dir / "anova_within_loss.tex")
    md += ["## Variance shares within each loss (%), with the range of cell means and the "
           "mean seed sd", "", md_table(wl, index=False, dec=4), ""]

    scatter_by_cell(final, base, "test_nmse_cal", "test_turnover", "Test NMSE (calibrated)",
                    "Daily one-way turnover", fig_dir / "nmse_vs_turnover")
    scatter_by_cell(final, base, "test_nmse_cal", "test_norm_regret", "Test NMSE (calibrated)",
                    "Normalized regret", fig_dir / "nmse_vs_regret")
    scatter_by_cell(final, base, "test_turnover", "test_ann_vol", "Daily one-way turnover",
                    "Annualized portfolio volatility", fig_dir / "turnover_vs_vol")
    for model in MODELS:
        if model in set(learned["model"]):
            tuning_figure(learned, model, fig_dir / f"tuning_{model}")

    if not args.no_disagreement:
        cached = res / "disagreement.npz"
        if not (res / "forecasts").is_dir() and cached.exists():
            # the per-stock forecasts are derived from licensed CRSP data and are not committed;
            # without them, reuse the pairwise matrices saved by the last full run
            runs = pd.concat([final, base], ignore_index=True)
            z = np.load(cached, allow_pickle=True)
            label = lambda df: df.fillna("").astype(str).to_numpy()  # noqa: E731
            assert (label(pd.DataFrame(z["runs"])) == label(runs[FACTORS + ["seed"]])).all(), \
                "disagreement.npz does not match the runs in tune/seeds.jsonl; rerun with forecasts"
            names, rank = z["names"], z["rank"]
        else:
            runs, names, rank = disagreement(final, base, res / "forecasts", cfg["k"])
        pt = pair_table(runs, names, rank)
        write_pairs_tex(pt, tab_dir / "pairs.tex")
        md += ["## Disagreement between runs that differ in one factor", "",
               md_table(pt), ""]
        # each learned run against closed-form OLS
        ols = runs.index[runs["loss"] == "ols"][0]
        vs = runs.assign(names_vs_ols=names[ols], rank_vs_ols=rank[ols])
        vs = vs[vs["loss"].isin(LOSSES)].groupby(FACTORS)[["names_vs_ols", "rank_vs_ols"]].mean()
        md += ["## Disagreement with closed-form OLS (mean over seeds)", "",
               md_table(vs), ""]
        np.savez(res / "disagreement.npz", names=names, rank=rank,
                 runs=runs[FACTORS + ["seed"]].astype(str).to_numpy())

    (res / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
