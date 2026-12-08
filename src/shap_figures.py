"""Figures for the SHAP lag attributions of src/shap_lags.py, in the style of Cortesi et al. (2026),
Figures 4 and A5 (bar plots of mean |SHAP| for the top 15 input positions, "Feature 99" = today).

    python src/shap_figures.py        # reads results/shap, writes figures/shap/*.png

Needs only results/shap/{runs.jsonl, mean_abs_shap.json} (committed); the per-row
results/shap/*.npz files, if present, refresh mean_abs_shap.json first.

  shap_bars.png      model (rows) x loss (columns), AdamW, median-validation seed
  shap_bars_mlp.png  MLP: loss (rows) x optimizer (columns), median-validation seed
  shap_profile.png   per model: cumulative share of mean |SHAP| within the last d days, and the
                     calibrated mean |SHAP| per day ago, one line per loss
  shap_turnover.png  recency of the attributions against test turnover, AdamW median cells

Bars are b * mean |SHAP| (b = the run's calibration slope), i.e. log-variance units, so that the
losses that do not learn the target's scale (pairwise, SPO+) share an axis with MSE and QLIKE;
the paper plots raw-output units. Shares (and so the ranking of positions) do not depend on b.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHAP = ROOT / "results" / "shap"
MEANS = SHAP / "mean_abs_shap.json"  # {per-row file name: mean |SHAP| per position (raw units)}
FIG = ROOT / "figures" / "shap"
P, TOP = 100, 15

MODELS = ("linear", "mlp", "cnn", "lstm")
MODEL_NAMES = {"linear": "Linear", "mlp": "MLP", "cnn": "CNN", "lstm": "LSTM"}
LOSSES = ("mse", "qlike", "pairwise", "dfl")
LOSS_NAMES = {"mse": "MSE", "qlike": "QLIKE", "pairwise": "Pairwise", "dfl": "SPO+"}
LOSS_COLORS = {"mse": "#2A78D6", "qlike": "#EB6834", "pairwise": "#1BAF7A", "dfl": "#EDA100"}  # checkpoint.tex
OPTIMIZERS = ("sgd", "sgdm", "adamw", "muon")
OPT_NAMES = {"sgd": "SGD", "sgdm": "SGD+mom.", "adamw": "AdamW", "muon": "Muon"}
MODEL_MARKERS = {"linear": "o", "mlp": "s", "cnn": "^", "lstm": "D"}
GRID, INK = "#E4E3DF", "#52514E"


def load():
    """{(model, optimizer, loss, role): (run record, calibrated mean |SHAP| per position)}

    The per-row SHAP files hold values for individual CRSP stock-days, so they are not committed.
    Each run's mean |SHAP| per position is an aggregate; it is cached in MEANS (committed), and the
    figures are rebuilt from that cache when the per-row files are absent."""
    cache = json.loads(MEANS.read_text()) if MEANS.exists() else {}
    out = {}
    for line in (SHAP / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (SHAP / r["file"]).exists():
            phi = np.load(SHAP / r["file"])["shap"].astype(np.float64)
            cache[r["file"]] = np.abs(phi).mean(0).tolist()
        mean_abs = np.asarray(cache[r["file"]], dtype=np.float64)
        out[r["model"], r["optimizer"], r["loss"], r["role"]] = (r, r["cal_b"] * mean_abs)
    MEANS.write_text(json.dumps(cache, indent=0, sort_keys=True) + "\n")
    return out


def style():
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 7.5, "axes.titleweight": "bold",
                         "savefig.dpi": 300, "savefig.bbox": "tight"})


def bar_panel(ax, imp, color, xmax, title, show_xlabel):
    """The paper's summary_plot(plot_type="bar", max_display=15): top positions by mean |SHAP|,
    largest on top, labelled "Feature k" (k = 99 is today)."""
    order = np.argsort(-imp)[:TOP]
    y = np.arange(TOP)[::-1]
    ax.barh(y, imp[order], height=0.7, color=color)
    ax.set_yticks(y, [f"Feature {k}" for k in order], fontsize=5.5)
    ax.tick_params(axis="y", length=0, pad=1)
    ax.tick_params(axis="x", labelsize=5.5, length=2)
    ax.set_xlim(0, xmax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, pad=3)
    if show_xlabel:
        ax.set_xlabel("mean(|SHAP value|) × b", fontsize=6)


def bars(data, rows, cols, key, row_name, col_name, color_of, path):
    imps = [data[key(r, c)][1] for r in rows for c in cols if key(r, c) in data]
    xmax = 1.05 * max(i.max() for i in imps)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(6.5, 1.95 * len(rows)))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ax = axes[i, j]
            if key(r, c) not in data:
                ax.axis("off")
                continue
            bar_panel(ax, data[key(r, c)][1], color_of(r, c), xmax,
                      f"{row_name(r)} · {col_name(c)}", i == len(rows) - 1)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


def profile(data, path):
    days = np.arange(1, P + 1)                   # day d ago is position P - d
    fig, axes = plt.subplots(2, len(MODELS), figsize=(6.5, 3.4), sharex=True, sharey="row")
    top = max(data[m, "adamw", l, "median"][1].max() for m in MODELS for l in LOSSES)
    for j, m in enumerate(MODELS):
        a, b = axes[0, j], axes[1, j]
        for loss in LOSSES:
            imp = data[m, "adamw", loss, "median"][1][::-1]   # index d - 1 = d days ago
            c = LOSS_COLORS[loss]
            a.plot(days, 100 * np.cumsum(imp) / imp.sum(), color=c, linewidth=1.5)
            b.plot(days, imp, color=c, linewidth=1.5)
        for ax in (a, b):
            ax.set_xscale("log")
            ax.grid(True, color=GRID, linewidth=0.5)
            ax.axvline(5, color=INK, linewidth=0.6, linestyle=":")
        a.set_title(MODEL_NAMES[m] + (" (approx.)" if m == "lstm" else ""), loc="left")
        a.set_ylim(0, 100)
        b.set_ylim(0, 1.05 * top)
        b.set_xticks([1, 5, 22, 100], ["1", "5", "22", "100"])
        b.set_xlabel("Days ago (1 = today)")
    axes[0, 0].set_ylabel("Share within last d days (%)")
    axes[1, 0].set_ylabel("mean |SHAP| × b")
    handles = [Line2D([], [], color=LOSS_COLORS[l], linewidth=1.5, label=LOSS_NAMES[l]) for l in LOSSES]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def turnover(data, path):
    cells = [(m, l) for m in MODELS for l in LOSSES]
    recs = [data[m, "adamw", l, "median"] for m, l in cells]
    share = np.array([r["share_last5"] for r, _ in recs])
    cal = np.array([imp[-5:].sum() for _, imp in recs])
    turn = 100 * np.array([r["test_turnover"] for r, _ in recs])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    for ax, x, label in ((axes[0], 100 * share, "Share of mean |SHAP| in the last 5 days (%)"),
                         (axes[1], cal, "mean |SHAP| × b, summed over the last 5 days")):
        for (m, l), xi, yi in zip(cells, x, turn):
            ax.scatter(xi, yi, s=26, marker=MODEL_MARKERS[m], color=LOSS_COLORS[l],
                       edgecolor="white", linewidth=0.8, zorder=3)
        rho = spearmanr(x, turn).statistic
        ax.set_title(f"Spearman {rho:.2f}", loc="left")
        ax.set_xlabel(label)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test turnover (%)")
    handles = ([Line2D([], [], linestyle="", marker="o", color=LOSS_COLORS[l], label=LOSS_NAMES[l])
                for l in LOSSES]
               + [Line2D([], [], linestyle="", marker=MODEL_MARKERS[m], color=INK, markerfacecolor="none",
                         label=MODEL_NAMES[m]) for m in MODELS])
    fig.legend(handles=handles, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    data = load()
    bars(data, MODELS, LOSSES, lambda m, l: (m, "adamw", l, "median"),
         lambda m: MODEL_NAMES[m], lambda l: LOSS_NAMES[l], lambda m, l: LOSS_COLORS[l],
         FIG / "shap_bars.png")
    bars(data, LOSSES, OPTIMIZERS, lambda l, o: ("mlp", o, l, "median"),
         lambda l: LOSS_NAMES[l], lambda o: OPT_NAMES[o], lambda l, o: LOSS_COLORS[l],
         FIG / "shap_bars_mlp.png")
    profile(data, FIG / "shap_profile.png")
    turnover(data, FIG / "shap_turnover.png")
    print("wrote", *sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
