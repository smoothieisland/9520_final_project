"""Figures for the presentation slides.

    python src/slide_figures.py        # writes figures/slides/*.png

  portfolio_pipeline.png   inputs -> forecast -> portfolio pipeline, with the three things that
                           matter (forecast accuracy, decision rule, turnover and costs) marked
                           under it; white background
  portfolio_pipeline_transparent.png   the same on a transparent background
  picking_hook.png         illustration: two forecasts with the same squared error, one picks the
                           right 4 of 10 stocks, the other makes 2 wrong picks
  turnover_simple.png      illustration: two equally accurate forecasters, one swaps 1 stock a
                           day, the other 4
  turnover_real.png        main test period, all 63 learned cells: test R^2 against daily turnover
  loss_table.png           Table tab:loss as bar panels: NMSE, rank corr., turnover, Sharpe before and
                           after costs, by training loss
  loss_vs_mse.png          the same as % improvement over MSE on one shared axis (right = better)
  anova_shares.png         Table tab:anova as 100% stacked bars (interactions summed)
  penalty_slope.png        Table tab:penalty: Sharpe after costs, no penalty -> best penalty, by loss
  cortesi_pair.png         Cortesi et al. (2026): CNN + Adam vs CNN + SGD, NMSE and daily turnover
  task_diagram.png         illustration: last 100 days of log volatility -> model -> tomorrow (brown)
  grid_blocks.png          the experiment grid: models x optimizers x losses as rounded blocks (brown)
  picking_real.png         main test period, MSE + AdamW (seed 1, all four models): share of squared
                           forecast error on stocks whose holding was right anyway, and where
                           holding mistakes and their regret fall by true volatility rank

    python src/slide_figures.py --compute   # first: builds results/slides/picking.npz from the
                                            # saved test forecasts (about 1 GB, a few minutes)

Font: Arimo (Arial's metrics and nearly identical shapes), from TeX Live.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "slides"
CACHE = ROOT / "results" / "slides" / "picking.npz"   # aggregates of licensed data: not committed
FONTS = Path("/orcd/software/community/001/pkg/tex-live/20251104/texmf-dist/fonts/truetype/google/arimo")

INK, MUTED, LINE = "#1F2328", "#5B6068", "#C9CDD3"
ACCENT = "#2A78D6"   # the report's blue
NAVY = "#0B2A4A"     # text on the light boxes
# light-to-deep blue, left to right; the last box (the outcome) is the report's blue
FILLS = ["#EEF4FD", "#DDEAFB", "#C8DCF8", "#ADCBF3", ACCENT]
EDGES = ["#D3E2F7", "#BDD5F5", "#A3C4F0", "#86B2EA", ACCENT]

INPUT = "Open, Close,\nHigh, Low,\nPast volatilities"   # the data block left of the steps
STEPS = ["Volatility\nforecast", "Rank\nstocks", "Hold 100\ncalmest", "Rebalance\ndaily", "Return\nafter costs"]
MARKS = {1: "Forecast accuracy", 2: "Decision rule", 3: "Turnover and costs"}   # step index -> label


def font():
    for f in FONTS.glob("Arimo-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Arimo", "savefig.dpi": 300})


def pipeline(path, transparent=False):
    W, H = 13.33, 2.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    boxes = [INPUT] + STEPS
    fills = ["#F4F5F7"] + FILLS
    edges = [LINE] + EDGES
    bw, bh, yb, gap = 1.75, 1.05, 1.85, 0.45        # box size, box centre height, gap between boxes
    left = (W - len(boxes) * bw - (len(boxes) - 1) * gap) / 2   # centre the row
    xs = [left + bw / 2 + i * (bw + gap) for i in range(len(boxes))]
    for i, (x, label) in enumerate(zip(xs, boxes)):
        last = i == len(boxes) - 1
        ax.add_patch(FancyBboxPatch((x - bw / 2, yb - bh / 2), bw, bh,
                                    boxstyle="round,pad=0,rounding_size=0.14",
                                    facecolor=fills[i], edgecolor=edges[i], linewidth=1.2))
        ax.text(x, yb, label, ha="center", va="center", fontsize=12.5 if i == 0 else 15,
                linespacing=1.15, fontweight="bold", color="white" if last else NAVY)
        if i:
            ax.add_patch(FancyArrowPatch((xs[i - 1] + bw / 2 + 0.06, yb), (x - bw / 2 - 0.06, yb),
                                         arrowstyle="-|>", mutation_scale=16, color=MUTED, linewidth=1.6))

    yt = 0.5                                       # label centre height
    for i, title in MARKS.items():
        x = xs[i + 1]                              # +1: the input block comes first
        ax.plot([x, x], [yb - bh / 2 - 0.06, yt + 0.2], color=ACCENT, linewidth=1.3,
                linestyle=(0, (2, 2)))
        ax.text(x, yt, title, ha="center", va="center", fontsize=14, fontweight="bold", color=ACCENT)

    fig.savefig(path, transparent=transparent, facecolor="none" if transparent else "white")
    plt.close(fig)


GRAY, LIGHT, BAD = "#9AA3AE", "#D5DAE1", "#D1495B"
RANK_EDGES = np.array([0, 50, 100, 150, 200, 300, 10_000])     # 0-based true-rank bins
RANK_LABELS = ["1-50", "51-100", "101-150", "151-200", "201-300", "301+"]


def compute(k=100):
    """Pooled over the MSE + AdamW runs at seed 1 of all four models, every test day: squared
    error of the calibrated forecast on stocks held or skipped correctly vs. by mistake, and the
    count and regret of mistakes by true rank. A mistake's regret is its distance from the
    cutoff in realized volatility, |c_i - c_(k)| / k, which sums to the day's regret."""
    sys.path.insert(0, str(ROOT / "src"))
    import panel
    d = panel.get(1, "paper")
    days = d.days("test")
    y, m = d.target(days), d.mask[days]
    cnt, reg = np.zeros(len(RANK_LABELS)), np.zeros(len(RANK_LABELS))
    se_ok = se_mis = 0.0
    runs = 0
    for g in ("grid_paper_fixed", "grid_paper_seq_cnn", "grid_paper_seq_lstm"):
        for line in (ROOT / "results" / g / "seeds.jsonl").read_text().splitlines():
            r = json.loads(line)
            if (r["optimizer"], r["loss"], r["seed"]) != ("adamw", "mse", 1):
                continue
            runs += 1
            s = r["cal_a"] + r["cal_b"] * np.load(ROOT / "results" / g / "forecasts" / r["forecast_file"])
            for t in range(len(days)):
                j = np.flatnonzero(m[t])
                yt, st = y[t, j], s[t, j]
                order = np.argsort(yt, kind="stable")
                rank = np.empty(len(j), int)
                rank[order] = np.arange(len(j))
                c = np.exp(yt / 2)
                held = np.zeros(len(j), bool)
                held[np.argsort(st, kind="stable")[:k]] = True
                mis = held != (rank < k)
                e2 = (st - yt) ** 2
                se_ok += e2[~mis].sum()
                se_mis += e2[mis].sum()
                b = np.searchsorted(RANK_EDGES, rank, side="right") - 1
                np.add.at(cnt, b, mis)
                np.add.at(reg, b, np.where(mis, np.abs(c - c[order[k - 1]]), 0.0) / k)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, cnt=cnt, reg=reg, se_ok=se_ok, se_mis=se_mis, runs=runs, days=len(days))
    print(f"{runs} runs x {len(days)} days -> {CACHE}")


def picking_hook(path):
    """Ten stocks, hold the 4 calmest. Both forecasts are off by 6 points on 4 stocks (same
    squared error); A errs on risky stocks, B near the cutoff."""
    true = np.array([10, 12, 14, 16, 18, 20, 25, 30, 35, 40], float)
    fa = true.copy(); fa[6:] += [6, -6, 6, -6]
    fb = true.copy(); fb[2:6] += [6, 6, -6, -6]
    k, cut = 4, 17
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    for ax, f, name, sub in ((axes[0], fa, "Forecast A", "errors on risky stocks"),
                             (axes[1], fb, "Forecast B", "errors near the cutoff")):
        held = np.zeros(10, bool); held[np.argsort(f, kind="stable")[:k]] = True
        best = np.arange(10) < k
        wrong = held != best
        mse = np.mean((f - true) ** 2)
        extra = (true[held].sum() - true[best].sum()) / k
        ax.set_xlim(6, 44); ax.set_ylim(6, 44); ax.set_aspect("equal")
        ax.fill_between([6, cut], 6, cut, color=FILLS[1], zorder=0)             # held and truly calm
        ax.plot([6, 44], [6, 44], color=LINE, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.axvline(cut, color=MUTED, lw=1, ls=":", zorder=1)
        ax.axhline(cut, color=MUTED, lw=1, ls=":", zorder=1)
        for x, fx in zip(true, f):
            if fx != x:
                ax.plot([x, x], [x, fx], color=GRAY, lw=1.6, zorder=2)
        ax.scatter(true[~wrong & held], f[~wrong & held], s=150, color=ACCENT, zorder=3, edgecolor="white", lw=1.5)
        ax.scatter(true[~wrong & ~held], f[~wrong & ~held], s=150, color=GRAY, zorder=3, edgecolor="white", lw=1.5)
        ax.scatter(true[wrong], f[wrong], s=230, color=BAD, zorder=4, edgecolor="white", lw=1.5, marker="X")
        ax.text(7.2, 15.8, "right picks", color=NAVY, fontsize=11.5, fontweight="bold", va="top")
        ax.text(cut + 0.5, 6.6, "\u2190 4 truly calmest", color=MUTED, fontsize=10.5, ha="left", va="bottom")
        ax.text(43, cut + 0.5, "held if forecast below", color=MUTED, fontsize=10.5, ha="right", va="bottom")
        ax.set_xlabel("True volatility (%)", fontsize=12, color=INK)
        ax.set_ylabel("Forecast volatility (%)", fontsize=12, color=INK)
        ax.tick_params(labelsize=10.5, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(LINE)
        ax.set_title(f"{name}: {sub}", fontsize=15, fontweight="bold", color=INK, loc="left", pad=12)
        verdict = "right 4 stocks" if not wrong.any() else f"{wrong.sum() // 2} wrong picks"
        extra_s = "none" if extra == 0 else f"{extra:+.1f} pts"
        ax.text(0.03, 0.97, f"Squared error  {mse:.1f}\n{verdict}\nExtra volatility  {extra_s}",
                transform=ax.transAxes, va="top", ha="left", fontsize=12.5, linespacing=1.5,
                color=BAD if wrong.any() else NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=LINE))
    handles = [plt.Line2D([], [], ls="", marker="o", ms=11, color=ACCENT, label="Held, correctly"),
               plt.Line2D([], [], ls="", marker="o", ms=11, color=GRAY, label="Skipped, correctly"),
               plt.Line2D([], [], ls="", marker="X", ms=13, color=BAD, label="Wrong pick"),
               plt.Line2D([], [], color=GRAY, lw=1.6, label="Forecast error")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, -0.06, "Illustration: 10 stocks, hold the 4 with the lowest forecast volatility.",
             ha="center", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=4)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def picking_real(path):
    z = np.load(CACHE)
    cnt, reg = z["cnt"] / z["cnt"].sum(), z["reg"] / z["reg"].sum()
    ok = float(z["se_ok"] / (z["se_ok"] + z["se_mis"]))
    fig = plt.figure(figsize=(13.33, 5.0))
    a = fig.add_axes([0.04, 0.30, 0.30, 0.38])
    b = fig.add_axes([0.45, 0.17, 0.53, 0.66])

    # left: where the squared forecast error falls
    a.barh([0], [ok], color=LIGHT, height=0.55)
    a.barh([0], [1 - ok], left=[ok], color=ACCENT, height=0.55)
    a.text(ok / 2, 0, f"{100 * ok:.0f}%", ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY)
    a.text(ok + (1 - ok) / 2, 0, f"{100 * (1 - ok):.0f}%", ha="center", va="center", fontsize=18,
           fontweight="bold", color="white")
    a.text(0, 0.55, "on stocks the portfolio\ngot right anyway", ha="left", va="bottom", fontsize=12, color=INK)
    a.text(1, 0.55, "on stocks it\ngot wrong", ha="right", va="bottom", fontsize=12, color=INK)
    a.set_xlim(0, 1); a.set_ylim(-0.5, 1.3); a.axis("off")
    a.set_title("Where the squared forecast error falls", fontsize=14, fontweight="bold", color=INK,
                loc="left", pad=40)

    # right: mistakes vs regret by true volatility rank
    x = np.arange(len(RANK_LABELS))
    w = 0.38
    b.bar(x - w / 2, cnt, w, color=GRAY, label="Share of wrong picks")
    b.bar(x + w / 2, reg, w, color=ACCENT, label="Share of regret (extra volatility)")
    for xi, cv, rv in zip(x, cnt, reg):
        b.text(xi - w / 2, cv + 0.008, f"{100 * cv:.0f}%", ha="center", fontsize=10.5, color=MUTED)
        b.text(xi + w / 2, rv + 0.008, f"{100 * rv:.0f}%", ha="center", fontsize=10.5, color=INK, fontweight="bold")
    b.plot([1.5, 1.5], [0, 0.33], color=MUTED, lw=1.2, ls=":")
    b.text(1.5, 0.335, "cutoff (100th)", ha="center", va="bottom", fontsize=10.5, color=MUTED)
    b.set_xticks(x, RANK_LABELS)
    b.set_xlabel("Stock's true volatility rank that day (1 = calmest)", fontsize=12, color=INK)
    b.set_ylim(0, 0.40)
    b.set_yticks([])
    for sp in ("top", "right", "left"):
        b.spines[sp].set_visible(False)
    b.spines["bottom"].set_color(LINE)
    b.tick_params(axis="x", labelsize=11, colors=INK, length=0)
    b.legend(loc="lower left", ncol=2, frameon=False, fontsize=11.5, bbox_to_anchor=(-0.01, 0.99))
    b.set_title("Near-cutoff mistakes are common but cheap; far misses cost the most",
                fontsize=14, fontweight="bold", color=INK, loc="left", pad=34)
    fig.text(0.04, 0.02, f"S&P 500, test May 2020-Dec 2024. Hold the 100 stocks with the lowest forecast; "
             f"MSE-trained Linear, MLP, CNN, LSTM (AdamW), pooled over {int(z['days'])} days.",
             fontsize=10, color=MUTED)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def cutoff_simple(path, k=100):
    """Illustration: stocks as a ranked list (calmest first); hold the first 100. The swap arrow
    across the cutoff is the only kind of forecast error that changes the portfolio."""
    W, H = 13.33, 2.9
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    held = ["1", "2", "3", "\u2026", "98", "99", "100"]
    skip = ["101", "102", "103", "\u2026", "500"]
    cw, ch, gap, cut_gap, y = 0.86, 0.78, 0.13, 0.62, 1.15
    total = (len(held) + len(skip)) * cw + (len(held) + len(skip) - 2) * gap + cut_gap
    x = (W - total) / 2
    centers = {}
    for group, fill, ink in ((held, ACCENT, "white"), (skip, LIGHT, INK)):
        for lab in group:
            if lab == "\u2026":
                ax.text(x + cw / 2, y + ch / 2, lab, ha="center", va="center", fontsize=22, color=MUTED)
            else:
                ax.add_patch(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=0.12",
                                            facecolor=fill, edgecolor="none"))
                ax.text(x + cw / 2, y + ch / 2, lab, ha="center", va="center", fontsize=16,
                        fontweight="bold", color=ink)
            centers[lab] = x + cw / 2
            x += cw + gap
        if group is held:
            x_cut = x - gap + cut_gap / 2
            x += cut_gap - gap
    ax.plot([x_cut, x_cut], [y - 0.25, y + ch + 0.25], color=NAVY, lw=2.2, ls=(0, (5, 3)))
    ax.text((centers["1"] + centers["100"]) / 2, y + ch + 0.32, "Hold", ha="center", va="bottom",
            fontsize=20, fontweight="bold", color=ACCENT)
    ax.text((centers["101"] + centers["500"]) / 2, y + ch + 0.32, "Skip", ha="center", va="bottom",
            fontsize=20, fontweight="bold", color=MUTED)
    # a swap across the cutoff: the only forecast error that changes the holdings
    ax.add_patch(FancyArrowPatch((centers["100"], y - 0.08), (centers["101"], y - 0.08), arrowstyle="<|-|>",
                                 mutation_scale=18, color=BAD, lw=2.2, connectionstyle="arc3,rad=0.55"))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def allocation_simple(path, k=100, seed=3):
    """Illustration: $1M split equally across the 100 stocks held, one square per stock, each a
    different shade of blue (a different stock, with its own volatility)."""
    from matplotlib.colors import LinearSegmentedColormap
    W, H = 13.33, 5.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    bx, by, bw, bh = 0.9, 1.75, 3.0, 1.6
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=NAVY, edgecolor="none"))
    ax.text(bx + bw / 2, by + bh / 2, "$1,000,000", ha="center", va="center", fontsize=26,
            fontweight="bold", color="white")
    ax.add_patch(FancyArrowPatch((bx + bw + 0.25, by + bh / 2), (5.55, by + bh / 2), arrowstyle="-|>",
                                 mutation_scale=22, color=MUTED, lw=2))

    blues = LinearSegmentedColormap.from_list("blues", ["#C8DCF8", ACCENT, "#0B3D7A"])
    shade = np.random.default_rng(seed).permutation(np.linspace(0, 1, k))
    gx, gy, cell, gap = 5.85, 0.55, 0.36, 0.06
    for i in range(k):
        r, c = divmod(i, 10)
        ax.add_patch(FancyBboxPatch((gx + c * (cell + gap), gy + (9 - r) * (cell + gap)), cell, cell,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=blues(shade[i]), edgecolor="none"))
    side = 10 * cell + 9 * gap
    ax.text(gx + side + 0.35, gy + side / 2 + 0.25, "100 stocks", ha="left", va="center",
            fontsize=18, fontweight="bold", color=INK)
    ax.text(gx + side + 0.35, gy + side / 2 - 0.25, "$10,000 each", ha="left", va="center",
            fontsize=16, fontweight="bold", color=ACCENT)
    fig.savefig(path, facecolor="white")
    plt.close(fig)

# Main test period, cell means over 5 seeds, (calibrated NMSE, daily turnover): the points of the
# report's Figure "tie" (formated_checkpoint.tex), all 63 learned cells
TIE = {
    "mse": [(0.5753, 0.1894), (0.5747, 0.1938), (0.5872, 0.1425), (0.5794, 0.1789), (0.5755, 0.2146),
            (0.5754, 0.2162), (0.5754, 0.2155), (0.5759, 0.2165), (0.5758, 0.2105), (0.5769, 0.1984),
            (0.5817, 0.1625), (0.5771, 0.1912), (0.5764, 0.1987), (0.5755, 0.2095), (0.5764, 0.2085),
            (0.5753, 0.2022)],
    "qlike": [(0.5787, 0.1994), (0.5786, 0.2011), (0.5827, 0.1780), (0.5846, 0.1979), (0.5795, 0.2390),
              (0.5774, 0.2318), (0.5783, 0.2351), (0.5786, 0.2180), (0.5810, 0.2076), (0.5858, 0.1540),
              (0.5794, 0.1980), (0.5817, 0.2254), (0.5810, 0.2350), (0.5821, 0.2299), (0.5823, 0.2327)],
    "pairwise": [(0.5852, 0.1490), (0.5854, 0.1498), (0.5856, 0.1459), (0.5848, 0.1509), (0.5858, 0.1581),
                 (0.5856, 0.1585), (0.5859, 0.1583), (0.5858, 0.1580), (0.5847, 0.1562), (0.5845, 0.1469),
                 (0.5845, 0.1568), (0.5866, 0.1613), (0.5850, 0.1521), (0.5853, 0.1595), (0.5850, 0.1555),
                 (0.5851, 0.1558)],
    "dfl": [(0.5830, 0.1478), (0.6189, 0.1536), (0.5915, 0.1399), (0.5835, 0.1478), (0.5848, 0.1611),
            (0.5888, 0.1705), (0.5840, 0.1647), (0.5838, 0.1644), (0.5855, 0.1542), (0.5947, 0.1440),
            (0.5852, 0.1447), (0.5967, 0.1541), (0.5820, 0.1525), (0.5832, 0.1627), (0.5843, 0.1549),
            (0.5823, 0.1566)],
}
LOSS_COLORS = {"mse": "#2A78D6", "qlike": "#EB6834", "pairwise": "#1BAF7A", "dfl": "#EDA100"}
LOSS_NAMES = {"mse": "MSE", "qlike": "QLIKE", "pairwise": "Pairwise", "dfl": "SPO+"}


def turnover_simple(path, n=10, days=5, seed=0):
    """Illustration: two equally accurate forecasters hold 10 stocks for 5 days. Each stock keeps
    its shade of blue; a red dot marks a stock bought that day. A swaps 1 stock a day, B swaps 4."""
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("blues", ["#C8DCF8", ACCENT, "#0B3D7A"])
    rng = np.random.default_rng(seed)
    W, H = 13.33, 4.6
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    cell, gap, dgap = 0.30, 0.05, 0.42
    col_h = n * cell + (n - 1) * gap
    block_w = days * cell + (days - 1) * dgap
    y0 = (H - col_h) / 2 - 0.15
    for b, (name, swaps, x0) in enumerate((("A", 1, 2.1), ("B", 4, 8.6))):
        shades = list(rng.permutation(np.linspace(0, 1, 60)))
        held = [shades.pop() for _ in range(n)]
        for d in range(days):
            new = set()
            if d > 0:
                for slot in rng.choice(n, swaps, replace=False):
                    held[slot] = shades.pop()
                    new.add(slot)
            x = x0 + d * (cell + dgap)
            for i in range(n):
                y = y0 + (n - 1 - i) * (cell + gap)
                ax.add_patch(FancyBboxPatch((x, y), cell, cell, boxstyle="round,pad=0,rounding_size=0.05",
                                            facecolor=blues(held[i]), edgecolor="none"))
                if i in new:
                    ax.add_patch(Circle((x + cell + 0.12, y + cell / 2), 0.065, color=BAD, lw=0))
            ax.text(x + cell / 2, y0 - 0.22, str(d + 1), ha="center", va="top", fontsize=13, color=MUTED)
        ax.text(x0 - 0.45, y0 + col_h / 2, name, ha="right", va="center", fontsize=30,
                fontweight="bold", color=INK)
        ax.text(x0 + block_w / 2, y0 + col_h + 0.3, f"{swaps} trade{'s' if swaps > 1 else ''} / day",
                ha="center", va="bottom", fontsize=18, fontweight="bold", color=BAD if swaps > 1 else ACCENT)
    xm = (2.1 + block_w + 0.2 + 8.6 - 0.8) / 2
    ax.text(xm, y0 + col_h / 2 + 0.1, "=", ha="center", va="center", fontsize=44, color=MUTED)
    ax.text(xm, y0 + col_h / 2 - 0.45, "same\naccuracy", ha="center", va="top", fontsize=14,
            color=MUTED, linespacing=1.1)
    ax.text(2.1 - 0.45 - 0.35, y0 - 0.22, "Day", ha="right", va="top", fontsize=13, color=MUTED)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def turnover_real(path):
    """Main test period: all 63 learned cells (model x optimizer x loss, mean over 5 seeds),
    accuracy (calibrated R^2 = 1 - NMSE) against daily turnover. Accuracy is nearly a vertical
    line; turnover spreads by loss."""
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for loss in ("mse", "qlike", "dfl", "pairwise"):     # pairwise last: it sits under SPO+
        pts = np.array(TIE[loss])
        ax.scatter(1 - pts[:, 0], 100 * pts[:, 1], s=60, color=LOSS_COLORS[loss], edgecolor="white",
                   linewidth=1.0, zorder=3, label=LOSS_NAMES[loss])
    h, l = ax.get_legend_handles_labels()
    order = [0, 1, 3, 2]
    allp = np.concatenate([np.array(v) for v in TIE.values()])
    lo, hi = 100 * allp[:, 1].min(), 100 * allp[:, 1].max()
    xb = 0.436
    ax.annotate("", (xb, lo), (xb, hi), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.6,
                                                         mutation_scale=16, shrinkA=0, shrinkB=0))
    ax.text(xb + 0.004, (lo + hi) / 2, f"{hi / lo:.1f}×", ha="left", va="center", fontsize=20,
            fontweight="bold", color=INK)
    ax.set_xlim(0.36, 0.46)
    ax.set_ylim(0, 30)
    ax.set_xlabel("Accuracy (test R²)", fontsize=16, color=INK)
    ax.set_ylabel("Daily turnover (%)", fontsize=16, color=INK)
    ax.tick_params(labelsize=13, colors=MUTED, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LINE)
    ax.grid(True, axis="y", color="#ECEEF1", lw=1)
    ax.set_axisbelow(True)
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", frameon=False, fontsize=14, handletextpad=0.2, borderaxespad=0.6)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)

# Table "tab:loss" (formated_checkpoint.tex): main test period, mean over all models, optimizers, seeds
LOSS_TABLE = {   # NMSE, rank corr., turnover, Sharpe, net Sharpe (10 bps)
    "mse": (0.577, 0.602, 0.197, 1.14, 0.74),
    "qlike": (0.581, 0.597, 0.212, 1.15, 0.72),
    "pairwise": (0.585, 0.611, 0.155, 1.15, 0.83),
    "dfl": (0.588, 0.610, 0.155, 1.16, 0.84),
}


def loss_table(path):
    """Table tab:loss as one row of bar panels. Each panel's axis is zoomed to its own range (bars
    start at the value marked under the panel, not at 0) so that differences are visible."""
    panels = [("Forecast error\n(NMSE)", "{:.3f}", "lower is better", 0.570, "{:.2f}"),
              ("Rank correlation", "{:.3f}", "higher is better", 0.590, "{:.2f}"),
              ("Daily turnover", "{:.1%}", "lower is better", 0.12, "{:.0%}"),
              ("Sharpe\nbefore costs", "{:.2f}", "higher is better", 1.13, "{:.2f}"),
              ("Sharpe\nafter costs", "{:.2f}", "higher is better", 0.65, "{:.2f}")]
    losses = ["mse", "qlike", "pairwise", "dfl"]
    fig, axes = plt.subplots(1, len(panels), figsize=(13.33, 3.9), sharey=True)
    y = np.arange(len(losses))[::-1]
    for j, (ax, (title, fmt, note, lo, lofmt)) in enumerate(zip(axes, panels)):
        vals = np.array([LOSS_TABLE[l][j] for l in losses])
        rng_ = vals.max() - vals.min()
        top = vals.max() + 0.75 * rng_     # zoomed: bars start at lo (marked under the panel), not 0
        ax.barh(y, vals - lo, left=lo, height=0.66, color=[LOSS_COLORS[l] for l in losses])
        ax.set_xlim(lo, top)
        for yi, v in zip(y, vals):
            ax.text(v + (top - lo) * 0.03, yi, fmt.format(v), va="center", ha="left", fontsize=14,
                    fontweight="bold", color=INK)
        ax.set_xticks([lo], [lofmt.format(lo)])
        ax.tick_params(axis="x", length=4, color=LINE, labelsize=11, labelcolor=MUTED)
        ax.set_title(title, fontsize=16, fontweight="bold", color=INK, pad=24, linespacing=1.05)
        ax.text(0.5, 1.02, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=12,
                color=MUTED)
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(LINE)
        ax.tick_params(axis="y", length=0, labelsize=15, pad=6)
    axes[0].set_yticks(y, [LOSS_NAMES[l] for l in losses])
    for t, l in zip(axes[0].get_yticklabels(), losses):
        t.set_color(INK); t.set_fontweight("bold")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def loss_vs_mse(path):
    """Table tab:loss as % improvement over MSE (sign flipped where lower is better, so right is
    always better), on one shared axis: ties on NMSE, rank correlation and Sharpe before costs;
    large gaps in turnover and Sharpe after costs."""
    panels = [("Forecast error\n(NMSE)", -1), ("Rank\ncorrelation", 1), ("Daily\nturnover", -1),
              ("Sharpe\nbefore costs", 1), ("Sharpe\nafter costs", 1)]
    losses = ["qlike", "pairwise", "dfl"]
    base = LOSS_TABLE["mse"]
    fig, axes = plt.subplots(1, len(panels), figsize=(13.33, 3.6), sharey=True)
    y = np.arange(len(losses))[::-1]
    lo, hi = -20, 30
    for j, (ax, (title, sign)) in enumerate(zip(axes, panels)):
        d = np.array([sign * 100 * (LOSS_TABLE[l][j] - base[j]) / base[j] for l in losses])
        ax.barh(y, d, height=0.62, color=[LOSS_COLORS[l] for l in losses])
        ax.axvline(0, color=INK, lw=1.4)
        for yi, v in zip(y, d):
            ax.text(v + (1.2 if v >= 0 else -1.2), yi, f"{v:+.0f}%" if abs(v) >= 9.95 else f"{v:+.1f}%",
                    va="center", ha="left" if v >= 0 else "right", fontsize=14, fontweight="bold", color=INK)
        ax.set_xlim(lo, hi)
        ax.set_title(title, fontsize=16, fontweight="bold", color=INK, pad=10, linespacing=1.05)
        ax.set_xticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=15, pad=6)
        ax.axvspan(0, hi, color="#F3F7FD", zorder=0)
    axes[0].set_yticks(y, [LOSS_NAMES[l] for l in losses])
    for t in axes[0].get_yticklabels():
        t.set_color(INK); t.set_fontweight("bold")
    fig.tight_layout(w_pad=0.8, rect=(0, 0.1, 1, 1))
    fig.text(0.5, 0.03, "Change vs. MSE (%)   ← worse  |  better →", ha="center", va="bottom",
             fontsize=14, color=MUTED)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# Table "tab:anova" (formated_checkpoint.tex): share of variance (%) across the 313 runs, sequential
# (Type I) ANOVA; columns L, O, M, MxO, MxL, OxL, MxOxL, seed
ANOVA = [("Rank correlation", (92.4, 0.0, 0.8, 0.4, 0.5, 0.2, 0.7, 5.0)),
         ("Volatility", (88.9, 0.2, 1.6, 0.3, 3.8, 0.1, 0.3, 4.8)),
         ("Regret", (84.7, 0.1, 5.1, 1.1, 2.6, 0.3, 0.9, 5.1)),
         ("Turnover", (67.8, 3.8, 10.5, 2.8, 4.9, 1.8, 2.8, 5.7)),
         ("Sharpe after costs", (60.3, 4.6, 13.3, 4.0, 4.2, 2.9, 2.9, 7.9)),
         ("Forecast error (NMSE)", (38.4, 2.8, 4.8, 4.5, 7.4, 11.9, 19.5, 10.8)),
         ("Sharpe before costs", (12.1, 2.3, 10.4, 9.0, 3.3, 6.9, 9.8, 46.2))]


def anova_shares(path):
    """Table tab:anova as 100% stacked bars: loss, model, optimizer, the four interactions summed,
    and seed. A divider separates the five trading metrics from NMSE and Sharpe before costs."""
    parts = [("Loss", NAVY, "white"), ("Model", "#5E8FCB", "white"), ("Optimizer", "#B9CFEA", INK),
             ("Interactions", "#8D8B85", "white"), ("Seed", "#E3E5E8", INK)]
    rows = []
    for name, (l, o, m, mo, ml, ol, mol, seed) in ANOVA:
        rows.append((name, (l, m, o, mo + ml + ol + mol, seed)))
    fig, ax = plt.subplots(figsize=(13.33, 5.2))
    gap_after = 4                                    # divider after the 5 trading metrics
    ys = [len(rows) - i + (0.5 if i <= gap_after else 0) for i in range(len(rows))]
    for y, (name, vals) in zip(ys, rows):
        left = 0
        for v, (lab, color, ink) in zip(vals, parts):
            ax.barh(y, v, left=left, height=0.72, color=color, edgecolor="white", linewidth=2)
            if v >= 8:
                ax.text(left + v / 2, y, f"{int(v + 0.5)}%", ha="center", va="center", fontsize=14,
                        fontweight="bold", color=ink)
            left += v
    ax.axhline((ys[gap_after] + ys[gap_after + 1]) / 2, xmin=0, xmax=1, color=LINE, lw=1.2, ls=(0, (4, 3)))
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=15, pad=8, labelcolor=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, label=l) for l, c, _ in parts], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=15, handlelength=1.2,
              handleheight=1.2, columnspacing=1.8)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# Table "tab:penalty" (formated_checkpoint.tex): Sharpe after costs at lambda = 0 and at the
# validation-chosen lambda*, mean over 5 seeds; and the 100-day rolling mean
PENALTY_NET = {"Linear": {"mse": (0.73, 1.07), "qlike": (0.74, 1.10), "pairwise": (0.84, 1.09), "dfl": (0.85, 1.08)},
               "MLP": {"mse": (0.89, 1.10), "qlike": (0.79, 1.08), "pairwise": (0.88, 1.12), "dfl": (0.92, 1.12)}}
ROLLING_NET = 1.10


def penalty_slope(path):
    """Table tab:penalty, Sharpe after costs: one line per loss from no penalty (lambda = 0) to the
    validation-chosen penalty (lambda*), one panel per model, with the 100-day rolling mean."""
    from matplotlib.lines import Line2D
    losses = ["mse", "qlike", "pairwise", "dfl"]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.4), sharey=True)
    for ax, (model, cells) in zip(axes, PENALTY_NET.items()):
        ax.axhline(ROLLING_NET, color=INK, lw=1.6, ls=(0, (6, 4)), zorder=1)
        for loss in losses:
            a, b = cells[loss]
            ax.plot([0, 1], [a, b], color=LOSS_COLORS[loss], lw=3.2, marker="o", markersize=11,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3, solid_capstyle="round")
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(0.6, 1.2)
        ax.set_xticks([0, 1], ["No penalty", "Best validation\npenalty"])
        ax.tick_params(axis="x", length=0, labelsize=16, labelcolor=INK, pad=10)
        ax.tick_params(axis="y", length=0, labelsize=14, labelcolor=MUTED)
        ax.set_yticks(np.arange(0.6, 1.21, 0.1))
        ax.grid(True, axis="y", color="#ECEEF1", lw=1)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(model, fontsize=20, fontweight="bold", color=INK, loc="left", pad=12)
    axes[1].text(-0.22, ROLLING_NET + 0.012, "100-day rolling mean", ha="left", va="bottom", fontsize=14,
                 color=INK)
    axes[0].set_ylabel("Sharpe after costs", fontsize=16, color=INK, labelpad=10)
    handles = [Line2D([], [], color=LOSS_COLORS[l], lw=3.2, marker="o", markersize=10,
                      markeredgecolor="white", label=LOSS_NAMES[l]) for l in losses]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=16,
               bbox_to_anchor=(0.5, 1.0), columnspacing=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=4)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# Cortesi et al. (2026), 2603.02620v1: Table 1 (test NMSE, mean over 13 runs) and Table A2 (Q1,
# lowest-volatility quintile, daily turnover). Same architecture, only the optimizer differs.
CORTESI_PAIR = [("CNN + Adam", 0.5747, 0.193, ACCENT), ("CNN + SGD", 0.5905, 0.069, NAVY)]


def cortesi_pair(path):
    """Two bar panels from Cortesi et al. (2026): nearly the same forecast error, about 3x the
    turnover. Bars start at zero."""
    panels = [("Forecast error (NMSE)", 1, "{:.3f}"), ("Daily turnover", 2, "{:.0%}")]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 3.4), sharey=True)
    y = np.arange(len(CORTESI_PAIR))[::-1]
    for ax, (title, col, fmt) in zip(axes, panels):
        vals = np.array([r[col] for r in CORTESI_PAIR])
        ax.barh(y, vals, height=0.62, color=[r[3] for r in CORTESI_PAIR])
        top = vals.max() * 1.3
        ax.set_xlim(0, top)
        for yi, v in zip(y, vals):
            ax.text(v + top * 0.02, yi, fmt.format(v), va="center", ha="left", fontsize=20,
                    fontweight="bold", color=INK)
        ax.set_title(title, fontsize=20, fontweight="bold", color=INK, pad=14)
        ax.set_xticks([])
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(LINE)
        ax.tick_params(axis="y", length=0, labelsize=18, pad=8, labelcolor=INK)
    axes[0].set_yticks(y, [r[0] for r in CORTESI_PAIR])
    fig.tight_layout(w_pad=4)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


BROWN = {"light": "#E9D8C0", "mid": "#C79A6B", "dark": "#8B5A2B", "deep": "#4E3019"}


def task_diagram(path, seed=4):
    """Illustration (synthetic series): the last 100 days of a stock's log volatility, one bar per
    day, go into the model, which outputs tomorrow's log volatility. Brown theme."""
    rng = np.random.default_rng(seed)
    x = np.zeros(100)
    for t in range(1, 100):                          # an AR(1) path with a volatility burst
        x[t] = 0.93 * x[t - 1] + rng.normal(0, 0.28) + (0.9 if t in (62, 63) else 0)
    h = 0.35 + 1.0 * (x - x.min()) / (x.max() - x.min())
    W, H = 13.33, 3.6
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    x0, base, bw, step = 1.35, 1.25, 0.042, 0.058
    for i, hi in enumerate(h):
        ax.add_patch(FancyBboxPatch((x0 + i * step, base), bw, hi, boxstyle="round,pad=0,rounding_size=0.012",
                                    facecolor=BROWN["mid"], edgecolor="none"))
    x1 = x0 + 99 * step + bw
    ax.plot([x0, x1], [base - 0.06, base - 0.06], color=BROWN["light"], lw=2)
    ax.text(x0, base - 0.2, "t − 99", ha="left", va="top", fontsize=15, color=MUTED)
    ax.text(x1, base - 0.2, "t", ha="right", va="top", fontsize=15, color=MUTED)
    ax.text((x0 + x1) / 2, base - 0.55, "Last 100 days", ha="center", va="top", fontsize=18,
            fontweight="bold", color=BROWN["deep"])

    mx, mw, mh = 8.1, 2.0, 1.25
    my = base + 0.7 - mh / 2
    ax.add_patch(FancyArrowPatch((x1 + 0.2, my + mh / 2), (mx - 0.15, my + mh / 2), arrowstyle="-|>",
                                 mutation_scale=24, color=BROWN["dark"], lw=2.2))
    ax.add_patch(FancyBboxPatch((mx, my), mw, mh, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=BROWN["deep"], edgecolor="none"))
    ax.text(mx + mw / 2, my + mh / 2, "Model", ha="center", va="center", fontsize=22,
            fontweight="bold", color="white")

    ox = mx + mw + 1.35
    ax.add_patch(FancyArrowPatch((mx + mw + 0.15, my + mh / 2), (ox - 0.2, my + mh / 2), arrowstyle="-|>",
                                 mutation_scale=24, color=BROWN["dark"], lw=2.2))
    oh, ow = h[-1], bw                               # one more bar, same width as the day bars
    ox += 0.2
    ax.add_patch(FancyBboxPatch((ox, base), ow, oh, boxstyle="round,pad=0,rounding_size=0.012",
                                facecolor=BROWN["deep"], edgecolor="none"))
    ax.text(ox + ow / 2, base + oh + 0.08, "?", ha="center", va="bottom", fontsize=24, fontweight="bold",
            color=BROWN["deep"])
    ax.plot([ox - 0.2, ox + ow + 0.2], [base - 0.06, base - 0.06], color=BROWN["light"], lw=2)
    ax.text(ox + ow / 2, base - 0.2, "t + 1", ha="center", va="top", fontsize=15, color=MUTED)
    ax.text(ox + ow / 2, base - 0.55, "Tomorrow", ha="center", va="top", fontsize=18, fontweight="bold",
            color=BROWN["deep"])
    ax.text(W / 2, H - 0.2, "Log volatility of one stock", ha="center", va="top", fontsize=16, color=BROWN["deep"])
    fig.savefig(path, facecolor="white")
    plt.close(fig)


GRID_COLS = [("Model", ["Linear", "MLP", "CNN", "LSTM"], "#F3E7D6"),
             ("Optimizer", ["SGD", "SGD + momentum", "AdamW", "Muon"], "#E7D2B4"),
             ("Loss", ["MSE", "QLIKE", "Pairwise", "SPO+"], "#D8B68E")]


def grid_blocks(path):
    """The experiment grid as three columns of rounded blocks (model x optimizer x loss), brown
    theme to match task_diagram.png."""
    W, H = 13.33, 4.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    bw, bh, gap, cgap = 3.0, 0.62, 0.16, 1.0
    total = 3 * bw + 2 * cgap
    x = (W - total) / 2
    ytop = H - 1.05
    for j, (head, names, fill) in enumerate(GRID_COLS):
        ax.text(x + bw / 2, ytop + 0.32, head, ha="center", va="bottom", fontsize=20, fontweight="bold",
                color=BROWN["deep"])
        for i, name in enumerate(names):
            y = ytop - i * (bh + gap) - bh
            ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.16",
                                        facecolor=fill, edgecolor="none"))
            ax.text(x + bw / 2, y + bh / 2, name, ha="center", va="center", fontsize=18, color=BROWN["deep"])
        if head == "Loss":                           # the factor this study adds
            lw_, lh_ = 1.25, 0.62
            ax.add_patch(FancyBboxPatch((x + (bw - lw_) / 2, ytop + 0.32 - 0.17), lw_, lh_,
                                        boxstyle="round,pad=0,rounding_size=0.14", facecolor="none",
                                        edgecolor=BROWN["dark"], lw=2.4))
        if j < 2:
            ymid = ytop - (4 * bh + 3 * gap) / 2
            ax.text(x + bw + cgap / 2, ymid, "×", ha="center", va="center", fontsize=34,
                    color=BROWN["dark"])
        x += bw + cgap
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    args = ap.parse_args()
    if args.compute:
        compute()
    font()
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline(OUT / "portfolio_pipeline.png")
    pipeline(OUT / "portfolio_pipeline_transparent.png", transparent=True)
    picking_hook(OUT / "picking_hook.png")
    cutoff_simple(OUT / "cutoff_simple.png")
    allocation_simple(OUT / "allocation_simple.png")
    turnover_simple(OUT / "turnover_simple.png")
    turnover_real(OUT / "turnover_real.png")
    loss_table(OUT / "loss_table.png")
    loss_vs_mse(OUT / "loss_vs_mse.png")
    anova_shares(OUT / "anova_shares.png")
    penalty_slope(OUT / "penalty_slope.png")
    cortesi_pair(OUT / "cortesi_pair.png")
    task_diagram(OUT / "task_diagram.png")
    grid_blocks(OUT / "grid_blocks.png")
    if CACHE.exists():
        picking_real(OUT / "picking_real.png")
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
