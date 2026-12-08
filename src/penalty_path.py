"""Stage 1 of the turnover-penalty experiment: the closed-form path of linear + MSE with a
penalty on day-over-day changes in cross-sectionally demeaned forecasts.

    python src/penalty_path.py [--pipeline paper] [--n-lambda 41]

For the linear model s = b + w'x on the 100 z-scored lags,
    d_{i,t} = (s_{i,t} - mean_j s_{j,t}) - (s_{i,t-1} - mean_j s_{j,t-1}) = w' dx~_{i,t},
with dx~ the change in the lag vector demeaned across the stocks eligible on both days, so
    P(w) = mean d^2 = w' S w,    S = mean dx~ dx~'
and the penalized least squares
    min (1/N)|y - Xw|^2 + lam * c * P(w)   ->   (X'X/N + lam c S) w = X'y/N
is a generalized ridge (the intercept is unpenalized). c = MSE(OLS) / P(OLS) on validation,
so lam = 0.1 means: for OLS, the penalty is a tenth of the loss. lam = 0 is OLS.

Every lam is evaluated as the grid evaluates a run (experiment.evaluate, 10 bps), on
validation and test, next to the rolling means of log variance written as weight vectors.
Writes results/penalty_path/{path.csv,weights.csv} and
figures/turnover_penalty/stage1_{path,weights}.{pdf,png}.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiment
import metrics
import panel

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "penalty_path"
FIG = ROOT / "figures" / "turnover_penalty"
CHUNK = 64
BLUE, ORANGE, GRAY, GRID, INK = "#2A78D6", "#EB6834", "#8D8B85", "#E4E3DF", "#52514E"


def _x1(x):
    return np.concatenate([np.ones(x.shape[:-1] + (1,)), x], axis=-1)


def stats(data, days):
    """X'X, X'y, y'y, N over eligible rows (with intercept), and S, n_pairs over day pairs
    (t-1, t) with both days in `days`, stocks eligible on both, demeaned across them."""
    p = data.lags + 1
    XtX, Xty, yty, N = np.zeros((p, p)), np.zeros(p), 0.0, 0
    S, n_pairs = np.zeros((p - 1, p - 1)), 0
    have = set(days.tolist())
    for i in range(0, len(days), CHUNK):
        d = days[i:i + CHUNK]
        x, y, m = data.features(d), data.target(d), data.mask[d]
        X, Y = _x1(x[m]), y[m]
        XtX += X.T @ X; Xty += X.T @ Y; yty += Y @ Y; N += len(Y)
        ok = np.array([t - 1 in have for t in d])
        if ok.any():
            prev = d[ok] - 1
            dx = x[ok] - data.features(prev)
            both = m[ok] & data.mask[prev]
            for dxt, bt in zip(dx, both):
                z = dxt[bt]
                z = z - z.mean(0)
                S += z.T @ z
                n_pairs += len(z)
    return XtX, Xty, yty, N, S / n_pairs, n_pairs


def rolling_coef(data, window):
    """Mean of the last `window` raw log variances, as coefficients on [1, z-scored lags]."""
    L = data.lags
    raw = np.zeros(L)
    raw[L - window:] = 1.0 / window  # features are oldest first
    mu, sd = np.asarray(data.x_mean).reshape(-1), np.asarray(data.x_std).reshape(-1)
    return np.concatenate([[raw @ mu], raw * sd])


def predict(data, days, B):
    """Forecasts (len(days), stocks, columns of B)."""
    out = [np.einsum("dnp,pk->dnk", _x1(data.features(days[i:i + CHUNK])), B)
           for i in range(0, len(days), CHUNK)]
    return np.concatenate(out).astype(np.float32)


def evaluate(rule, data, S_hat, days, prefix, cal=None):
    rows = []
    y, m = data.target(days), data.mask[days]
    for j in range(S_hat.shape[-1]):
        s = S_hat[..., j].astype(np.float64)
        r = experiment.evaluate(rule, data, s, days, prefix)
        r[prefix + "net_sharpe"] = r[prefix + "net_ann_return"] / r[prefix + "ann_vol"]
        if cal is not None:
            a, b = cal[j]
            r[prefix + "nmse_cal"] = metrics.nmse(a + b * s, y, m)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="paper")
    ap.add_argument("--n-lambda", type=int, default=41)
    args = ap.parse_args()
    data = panel.get(1, pipeline=args.pipeline)
    rule = experiment.make_rules({"rule": "bottomk", "k": 100}, data)
    tr, va, te = data.days("train"), data.days("val"), data.days("test")

    XtX, Xty, _, N, S, n_tr = stats(data, tr)
    A, b = XtX / N, Xty / N
    Sp = np.zeros_like(A); Sp[1:, 1:] = S  # intercept unpenalized
    w_ols = np.linalg.solve(A, b)

    # scale: MSE(OLS) / P(OLS) on validation
    XtXv, Xtyv, ytyv, Nv, Sv, n_va = stats(data, va)
    mse_ols = (ytyv - 2 * w_ols @ Xtyv + w_ols @ XtXv @ w_ols) / Nv
    p_ols = w_ols[1:] @ Sv @ w_ols[1:]
    c = mse_ols / p_ols
    print(f"train rows {N}, train pairs {n_tr}; validation MSE(OLS) {mse_ols:.4f}, "
          f"P(OLS) {p_ols:.5f}, c = {c:.2f}")

    lams = np.concatenate([[0.0], np.logspace(-3, 2, args.n_lambda - 1)])
    W = np.stack([np.linalg.solve(A + lam * c * Sp, b) for lam in lams], axis=1)
    refs = {"rolling22": rolling_coef(data, 22), "rolling100": rolling_coef(data, 100)}
    B = np.concatenate([W, np.stack(list(refs.values()), axis=1)], axis=1)
    names = [f"lam={lam:.4g}" for lam in lams] + list(refs)

    s_val = predict(data, va, B)
    y_val, m_val = data.target(va), data.mask[va]
    cal = [experiment.affine_calibration(s_val[..., j].astype(np.float64), y_val, m_val)
           for j in range(B.shape[1])]
    val = evaluate(rule["val"], data, s_val, va, "val_")
    del s_val
    test = evaluate(rule["test"], data, predict(data, te, B), te, "test_", cal)

    P_val = np.array([B[1:, j] @ Sv @ B[1:, j] for j in range(B.shape[1])])
    path = pd.concat([pd.DataFrame({"name": names, "lam": list(lams) + [np.nan] * len(refs),
                                    "penalty_val": P_val, "weight_sum": [
                                        float((B[1:, j] / np.asarray(data.x_std).reshape(-1)).sum())
                                        for j in range(B.shape[1])]}), val, test], axis=1)
    RES.mkdir(parents=True, exist_ok=True)
    path.to_csv(RES / "path.csv", index=False)
    raw = B[1:] / np.asarray(data.x_std).reshape(-1, 1)  # weights on raw log variance
    pd.DataFrame(raw[::-1], columns=names).rename_axis("days_ago").to_csv(RES / "weights.csv")

    cols = ["name", "val_net_sharpe", "test_nmse_cal", "test_rank_corr", "test_norm_regret",
            "test_turnover", "test_sharpe", "test_net_sharpe"]
    with pd.option_context("display.width", 200):
        print(path[cols].round(4).to_string(index=False))
    best = path.iloc[:len(lams)]["val_net_sharpe"].idxmax()
    print(f"validation picks {path.loc[best, 'name']}: "
          + ", ".join(f"{k} {path.loc[best, k]:.4f}" for k in cols[1:]))
    figures(path.iloc[:len(lams)], path.iloc[len(lams):], raw[::-1, :len(lams)], lams, best)


def figures(path, refs, raw, lams, best):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False})
    FIG.mkdir(parents=True, exist_ok=True)
    x = path["lam"].to_numpy()
    xp = np.where(x > 0, x, x[1] / 3)  # plot lam = 0 one step left of the grid, labeled
    panels = [("test_net_sharpe", "Net Sharpe (10 bps)"), ("test_turnover", "Daily turnover"),
              ("test_nmse_cal", "Calibrated NMSE")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), constrained_layout=True)
    styles = {"rolling22": ("--", ORANGE, "Rolling mean (22)"), "rolling100": (":", INK, "Rolling mean (100)")}
    for ax, (col, title) in zip(axes, panels):
        ax.set_xscale("log")
        ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.plot(xp, path[col], color=BLUE, linewidth=2, marker="o", markersize=2.5, label="Linear + MSE + penalty")
        if col == "test_net_sharpe":
            ax.plot(xp, path["val_net_sharpe"], color=GRAY, linewidth=1.5, label="(validation)")
        for _, r in refs.iterrows():
            ls, colr, lab = styles[r["name"]]
            ax.axhline(r[col], color=colr, linestyle=ls, linewidth=1.5, label=lab)
        ax.axvline(xp[best], color=INK, linewidth=0.6)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Penalty weight $\\lambda$ (log; left end = OLS)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"stage1_path.{ext}", dpi=200)

    fig, ax = plt.subplots(figsize=(4.6, 2.9), constrained_layout=True)
    ago = np.arange(1, raw.shape[0] + 1)
    show = [0] + [int(np.argmin(abs(lams - v))) for v in (0.01, 0.1, 1, 10)]
    shades = ["#0B3D7A", "#1D5FB0", "#2A78D6", "#6FA6E6", "#B4D1F2"]
    for j, colr in zip(show, shades):
        ax.plot(ago, raw[:, j], color=colr, linewidth=2,
                label="OLS ($\\lambda$ = 0)" if j == 0 else f"$\\lambda$ = {lams[j]:.2g}")
    ax.plot(ago, np.full_like(ago, 0.01, dtype=float), color=INK, linestyle=":", linewidth=1.5,
            label="Rolling mean (100)")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 22, 50, 100], ["today", "2", "5", "10", "22", "50", "100"])
    ax.minorticks_off()
    ax.axhline(0, color=INK, linewidth=0.6)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("Lag (days ago, log scale)"); ax.set_ylabel("Weight on log variance")
    ax.legend(frameon=False, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"stage1_weights.{ext}", dpi=200)
    print(f"wrote {RES}/path.csv, weights.csv and {FIG}/stage1_*.pdf/png")


if __name__ == "__main__":
    main()
