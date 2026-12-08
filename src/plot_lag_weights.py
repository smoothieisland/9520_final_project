"""OLS weights on the 100 log-variance lags, next to the rolling-mean baselines' flat weights.

    python src/plot_lag_weights.py [--pipeline paper]

Fits the paper's OLS benchmark (baselines.fit("ols")) on the training days, converts its
coefficients on z-scored lags to weights on raw log variance (beta_j / std_j), and writes
figures/lag_weights/ols_vs_rolling.{pdf,png} plus the numbers to weights.csv. Left panel:
weight per lag. Right panel: cumulative share of the total weight within the last d days.

If results/penalty_path/weights.csv exists (src/penalty_path.py), the closed-form weights of
linear + MSE with the turnover penalty are drawn too, at the lambdas nearest SHOW_LAMBDAS.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import baselines
import panel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "lag_weights"
OLS_COLOR, R22_COLOR, R100_COLOR = "#2A78D6", "#EB6834", "#52514E"  # checkpoint.tex lossmse, lossqlike, inkmuted
GRID, INK = "#E4E3DF", "#52514E"
PATH_WEIGHTS = ROOT / "results" / "penalty_path" / "weights.csv"
SHOW_LAMBDAS = (0.01, 0.1, 1, 10)
LAM_COLORS = ("#1D5FB0", "#2A78D6", "#6FA6E6", "#A9CAF0")  # one blue, lighter as lambda grows
OLS_DARK = "#0B3D7A"  # OLS is the darkest step (lambda = 0) when the lambda curves are drawn


def penalty_weights():
    """{lambda: weights by days ago (0 = today)} from stage 1, or {} if it has not run."""
    if not PATH_WEIGHTS.exists():
        return {}
    df = pd.read_csv(PATH_WEIGHTS, index_col="days_ago")
    lams = {float(c.split("=")[1]): c for c in df.columns if c.startswith("lam=")}
    out = {}
    for target in SHOW_LAMBDAS:
        lam = min(lams, key=lambda v: abs(np.log(v / target)) if v > 0 else np.inf)
        out[lam] = df[lams[lam]].to_numpy()
    return out


def ols_weights(data, train_days):
    """Weights on raw log variance by days ago (0 = today), and the intercept."""
    beta = baselines._fit_pooled(baselines._ols_features, data, train_days)
    w = beta[1:] / np.asarray(data.x_std).reshape(-1)  # features are oldest first
    return w[::-1], beta[0] - float(np.sum(beta[1:] * np.asarray(data.x_mean).reshape(-1)
                                           / np.asarray(data.x_std).reshape(-1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="paper")
    args = ap.parse_args()
    data = panel.get(1, pipeline=args.pipeline)
    w, intercept = ols_weights(data, data.days("train"))
    L = len(w)
    ago = np.arange(L)
    r100 = np.full(L, 1 / L)
    r22 = np.where(ago < 22, 1 / 22, 0.0)

    pen = penalty_weights()
    ols_c = OLS_DARK if pen else OLS_COLOR
    share = lambda v: np.cumsum(v) / v.sum()  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"days_ago": ago, "ols": w, "rolling22": r22, "rolling100": r100,
                  "ols_cum_share": share(w)}).to_csv(OUT / "weights.csv", index=False)
    print(f"OLS: sum of weights {w.sum():.3f}, intercept {intercept:.3f}, "
          f"negative weights {int((w < 0).sum())}/{L}")
    for d in (1, 5, 22, 50):
        print(f"  share of total weight in the last {d:>2} days: OLS {share(w)[d - 1]:.1%}, "
              f"rolling(22) {share(r22)[d - 1]:.1%}, rolling(100) {share(r100)[d - 1]:.1%}")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    x = ago + 1  # days ago, 1 = today, so the log axis can start at today
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 22, 50, 100], ["today", "2", "5", "10", "22", "50", "100"])
        ax.minorticks_off()
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Lag (days ago, log scale)")
    a.axhline(0, color=INK, linewidth=0.6)
    a.plot(x, w, color=ols_c, linewidth=2, marker="o", markersize=3, label="OLS ($\\lambda$ = 0)")
    for (lam, v), c in zip(pen.items(), LAM_COLORS):
        a.plot(x, v, color=c, linewidth=1.8, label=f"$\\lambda$ = {lam:.2g}")
    a.step(x, r22, where="post", color=R22_COLOR, linewidth=2, linestyle="--", label="Rolling mean (22)")
    a.plot(x, r100, color=R100_COLOR, linewidth=2, linestyle=":", label="Rolling mean (100)")
    a.set_ylabel("Weight on log variance")
    a.set_title("Weight per lag", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=7)

    b.plot(x, 100 * share(w), color=ols_c, linewidth=2, label="OLS ($\\lambda$ = 0)")
    for (lam, v), c in zip(pen.items(), LAM_COLORS):
        b.plot(x, 100 * share(v), color=c, linewidth=1.8)
    b.plot(x, 100 * share(r22), color=R22_COLOR, linewidth=2, linestyle="--", label="Rolling mean (22)")
    b.plot(x, 100 * share(r100), color=R100_COLOR, linewidth=2, linestyle=":", label="Rolling mean (100)")
    b.set_ylim(0, 105)
    b.set_ylabel("Share of total weight (%)")
    b.set_title("Cumulative weight within the last d days", loc="left", fontsize=9)
    b.set_yticks([0, 25, 50, 75, 100])
    # OLS's share on today (weight 0.247 / sum 0.967) as an extra left tick in its color, the
    # label nudged up so it clears the "25" label
    today = 100 * share(w)[0]
    r = b.secondary_yaxis("left")
    r.spines["left"].set_visible(False)
    r.set_yticks([today], [f"{today:.1f}"])
    r.tick_params(colors=ols_c, labelsize=8, length=5, width=1.2)
    from matplotlib.transforms import ScaledTranslation
    for lab in r.get_yticklabels():
        lab.set_transform(lab.get_transform() + ScaledTranslation(0, 7 / 72, fig.dpi_scale_trans))
    x0 = b.get_xlim()[0]  # dotted guide from the tick to where the OLS curve starts (today)
    b.plot([x0, 1], [today, today], color=ols_c, linewidth=1, linestyle=":", clip_on=False)
    b.set_xlim(left=x0)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"ols_vs_rolling.{ext}", dpi=200)
    print(f"wrote {OUT}/ols_vs_rolling.pdf, .png, weights.csv")


if __name__ == "__main__":
    main()
