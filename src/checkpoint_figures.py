"""Pgfplots figures and table numbers for the Results section of checkpoint.tex.

    python src/checkpoint_figures.py [grid_paper_fixed]

Prints the numbers the tables quote, then each figure's pgfplots code between
"%%% BEGIN <name>" and "%%% END" lines; checkpoint.tex holds a copy of that code inline.
Excludes the non-converged linear-SGD-QLIKE cell by name: with hyperparameters reused from
another grid, grid_analysis.fallback_cells has only one tuning point per cell and cannot
detect it.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse

import numpy as np
import pandas as pd

from grid_analysis import (BASELINES, FACTORS, LABEL, LOSSES, METRICS, OPTIMIZERS, PAIRED, ROOT,
                           anova_shares, load, paired_vs)

FAILED = ("linear", "sgd", "qlike")
# Drawing order: pairwise last, since it sits inside the SPO+ cluster
LOSS_MARK = {"mse": "*", "qlike": "square*", "dfl": "triangle*", "pairwise": "diamond*"}
LOSS_SIZE = {"mse": 2.4, "qlike": 2.2, "dfl": 3.0, "pairwise": 2.8}
AXIS = "axis lines*=left, axis line style={-}, grid style={gridline}, tick style={inkmuted}, tick label style={font=\\scriptsize}"


def tie_figure(final, base):
    """Each cell's calibrated NMSE and turnover."""
    cells = final.groupby(FACTORS)[["test_nmse_cal", "test_turnover"]].mean().reset_index()
    out = ["\\begin{tikzpicture}", "\\begin{axis}[",
           "  width=0.92\\textwidth, height=6.2cm, " + AXIS + ", grid=major,",
           "  xmin=0.57, xmax=0.60, ymin=0.14, ymax=0.28,",
           "  xtick distance=0.005, ytick distance=0.02,",
           "  x tick label style={/pgf/number format/.cd, fixed, fixed zerofill, precision=3},",
           "  y tick label style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2},",
           "  scaled ticks=false,",
           "  xlabel={Calibrated test NMSE (lower is more accurate)}, ylabel={Daily turnover},",
           "  label style={font=\\small},",
           "  legend style={at={(0.02,0.98)}, anchor=north west, draw=none, fill=none, font=\\footnotesize, legend columns=3, /tikz/every even column/.append style={column sep=6pt}},",
           "]"]
    for loss, mark in LOSS_MARK.items():
        c = cells[cells["loss"] == loss]
        pts = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(c["test_nmse_cal"], c["test_turnover"]))
        out += [f"\\addplot[only marks, mark={mark}, mark size={LOSS_SIZE[loss]}pt, color=loss{loss}, "
                "mark options={draw=white, line width=0.2pt}]",
                f"  coordinates {{{pts}}};", f"\\addlegendentry{{{LABEL[loss]}}}"]
    for name, mark in (("ols", "+"), ("har", "x")):
        b = base[base["loss"] == name].iloc[0]
        out += [f"\\addplot[only marks, mark={mark}, mark size=3.2pt, line width=1pt, color=black]",
                f"  coordinates {{({b['test_nmse_cal']:.4f},{b['test_turnover']:.4f})}};",
                f"\\addlegendentry{{{LABEL[name].split(' (')[0]}}}"]
    return out + ["\\end{axis}", "\\end{tikzpicture}"]


def effects_figure(rows):
    """Dot and 95% interval for each one-factor change, on turnover and net Sharpe."""
    panels = [("test_turnover", "Change in daily turnover"), ("test_net_sharpe", "Change in Sharpe after costs")]
    ys = [7.2, 6.2, 5.2, 3.6, 2.6, 1.6, 0.0]
    ticks = ",".join(str(y) for y in ys)
    labels = ",".join("{" + r[0] + "}" for r in rows)
    out = ["\\begin{tikzpicture}", "\\begin{groupplot}[",
           "  group style={group size=2 by 1, horizontal sep=9pt, yticklabels at=edge left},",
           "  scale only axis, width=4.0cm, height=5.0cm, " + AXIS + ", xmajorgrids,",
           f"  ymin=-0.6, ymax=7.8, ytick={{{ticks}}}, yticklabels={{{labels}}},",
           "  y tick style={draw=none}, scaled x ticks=false,",
           "  x tick label style={/pgf/number format/.cd, fixed},",
           "  title style={font=\\footnotesize, at={(0,1)}, anchor=south west, inner xsep=0pt},",
           "]"]
    for metric, title in panels:
        lim = max(abs(r[metric]) + r[metric + "_ci"] for _, _, r in rows) * 2.5
        out.append(f"\\nextgroupplot[title={{{title}}}, xmin={-lim:.3f}, xmax={lim:.3f}]")
        out.append("\\draw[inkmuted, line width=0.5pt] (axis cs:0,-0.6) -- (axis cs:0,7.8);")
        for y, (_, color, r) in zip(ys, rows):
            x, ci = r[metric], r[metric + "_ci"]
            out.append(f"\\addplot[only marks, mark=*, mark size=1.7pt, color={color}, "
                       "error bars/.cd, x dir=both, x explicit, error bar style={line width=0.7pt}] "
                       f"coordinates {{({x:.4f},{y}) +- ({ci:.4f},0)}};")
            anchor, shift = ("west", 3) if x >= 0 else ("east", -3)
            end = x + ci if x >= 0 else x - ci
            text = f"{x:+.3f}".replace("-", "$-$")
            out.append(f"\\node[anchor={anchor}, xshift={shift}pt, font=\\scriptsize] at (axis cs:{end:.4f},{y}) {{{text}}};")
    return out + ["\\end{groupplot}", "\\end{tikzpicture}"]


def disagreement_table(name, failed=FAILED):
    """Held-name and rank disagreement by the one factor that differs, from the saved matrices."""
    d = np.load(ROOT / "results" / name / "disagreement.npz", allow_pickle=True)
    runs = pd.DataFrame(d["runs"], columns=FACTORS + ["seed"])
    keep = runs.index[runs["loss"].isin(LOSSES) & ~(runs[FACTORS].apply(tuple, axis=1) == failed)]
    keys = FACTORS + ["seed"]
    rows = []
    v = runs[keys].to_numpy()
    for a, i in enumerate(keep):
        for j in keep[a + 1:]:
            diff = np.flatnonzero(v[i] != v[j])
            if len(diff) == 1:
                rows.append({"differs": keys[diff[0]], "names": d["names"][i, j], "rank": d["rank"][i, j]})
    return pd.DataFrame(rows).groupby("differs").agg(pairs=("names", "size"), names=("names", "mean"),
                                                     rank=("rank", "mean"))


def disagreement_figure(t):
    order = ["optimizer", "seed", "model", "loss"]
    pts = " ".join(f"({100 * t.loc[o, 'names']:.2f},{4 - i})" for i, o in enumerate(order))
    labels = ",".join(f"{{Only the {o} differs}}" for o in reversed(order))
    return ["\\begin{tikzpicture}", "\\begin{axis}[",
            "  xbar, scale only axis, width=7.2cm, height=2.5cm, " + AXIS + ", xmajorgrids,",
            "  xmin=0, xmax=10, ymin=0.4, ymax=4.6, ytick={1,2,3,4},",
            f"  yticklabels={{{labels}}}, y tick style={{draw=none}},",
            "  xlabel={Held stocks that differ between two runs (\\%)}, label style={font=\\footnotesize},",
            "  bar width=9pt, nodes near coords, nodes near coords align=horizontal, point meta=x,",
            "  nodes near coords style={font=\\scriptsize, /pgf/number format/.cd, fixed, fixed zerofill, precision=1},",
            "]",
            f"\\addplot[fill=barneutral, draw=none] coordinates {{{pts}}};",
            "\\end{axis}", "\\end{tikzpicture}"]


def show(name, lines):
    print(f"%%% BEGIN {name}")
    print("\n".join(lines))
    print("%%% END")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="grid_paper_fixed")
    args = ap.parse_args()

    final, base, _ = load(args.name)
    final = final[final[FACTORS].apply(tuple, axis=1) != FAILED].copy()
    print(f"{len(final)} runs in {final.groupby(FACTORS).ngroups} cells")

    by_loss = paired_vs(final)
    by_opt = paired_vs(final, "adamw", "optimizer", OPTIMIZERS)
    by_model = paired_vs(final, "linear", "model", ["linear", "mlp"])
    rows = [(f"{LABEL[l]} vs. MSE", f"loss{l}", by_loss.loc[l]) for l in ("qlike", "pairwise", "dfl")]
    rows += [(f"{LABEL[o]} vs. AdamW", "barneutral", by_opt.loc[o]) for o in ("sgd", "sgdm", "muon")]
    rows += [("MLP vs. linear", "barneutral", by_model.loc["mlp"])]
    print(pd.DataFrame({lab: r for lab, _, r in rows}).T[
        [c for m in ("test_turnover", "test_net_sharpe", "test_nmse_cal", "test_sharpe") for c in (m, m + "_ci")]
        + ["pairs"]].round(4).to_string())

    t = disagreement_table(args.name)
    print(t.round(4).to_string())

    cols = ["test_nmse_cal", "test_rank_corr", "test_norm_regret", "test_turnover", "test_ann_vol",
            "test_sharpe", "test_ann_return", "test_net_ann_return", "test_net_sharpe",
            "test_paper_q1_turnover", "test_paper_q1_sharpe"]
    summary = pd.concat([final.groupby("loss")[cols].mean().loc[LOSSES],
                         base.set_index("loss")[cols].loc[BASELINES]])
    summary["cost"] = summary["test_ann_return"] - summary["test_net_ann_return"]
    print(summary.T.round(4).to_string())

    shares = pd.DataFrame({m: anova_shares(final, m) for m in METRICS if m in PAIRED}).T.mul(100)
    inter = ["model:optimizer", "model:loss", "optimizer:loss", "model:optimizer:loss"]
    print(pd.DataFrame({"loss": shares["loss"], "opt": shares["optimizer"], "model": shares["model"],
                        "inter": shares[inter].sum(axis=1), "seed": shares["seed (residual)"]}).round(1).to_string())
    cells = final.groupby(FACTORS)[cols].mean().reset_index()
    print(cells.groupby("loss")[["test_nmse_cal", "test_turnover", "test_net_sharpe"]].agg(["min", "max"]).round(4).to_string())

    show("tie_vs_turnover", tie_figure(final, base))
    show("paired_effects", effects_figure(rows))
    show("disagreement", disagreement_figure(t))


if __name__ == "__main__":
    main()
