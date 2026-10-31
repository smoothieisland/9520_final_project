"""Samples from the volatility matrix, and the paper's OLS benchmark.

    python src/windows.py          # needs data/processed/gk_var_matrix.parquet (src/volatility.py)

Follows src/pipeline/walkforward.py and src/benchmarks/benchmark.py of
github.com/FedericoCortesi/finNN_code, with config/yaml_configs/vol_mlp.yaml
(step 1257, ratios 3/1/1, lags 100, clip 0.1, scale_type logstandard):

  1. split      : one chronological train/val/test cut       (walkforward.py:87-111)
  2. windows    : 100 lags + next-day target inside each split (walkforward.py:113-235)
  3. clip       : drop samples outside pooled training percentiles (walkforward.py:412-440)
  4. scale      : log, then z-score with training statistics  (pipeline_utils.py:11, logstandard)
  5. benchmark  : OLS with a constant on train+val, scored on test by
                  NMSE = MSE / Var(y_test) in the scaled space  (benchmark.py:527-600, 729-735)

The paper reports test NMSE 0.5751 for OLS (Table 1).

Arrays are float64 like theirs but never concatenated: scaler statistics and the OLS
normal equations are accumulated over the pieces, so peak memory stays near 4 GB.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent.parent
MATRIX_PATH = ROOT / "data" / "processed" / "gk_var_matrix.parquet"
STEP, RATIOS, LAGS, CLIP = 1257, (3, 1, 1), 100, 0.1
PAPER_OLS_NMSE = 0.5751


def split_bounds(T, step=STEP, ratios=RATIOS):
    """(start, stop) day ranges of train, val, test: the first fold of _walk_forward."""
    a = 0
    b = a + ratios[0] * step
    c = b + ratios[1] * step
    d = c + ratios[2] * step
    if d > T:
        raise ValueError(f"need {d} days, have {T}")
    return (a, b), (b, c), (c, d)


def make_windows(V, start, stop, lags=LAGS):
    """Samples whose 101 days all lie in [start, stop) and are all present.

    V is (days, stocks). Row i of X is (V[a], ..., V[a+lags-1]) for one stock, with
    feature lags-1 the most recent day, and y[i] = V[a+lags]. Rows are ordered by window
    start a, then by stock column, as in _build_master_df. Returns X, y, a, stock.
    """
    block = V[start:stop]
    X, y, starts, stocks = [], [], [], []
    for j in range(V.shape[1]):
        w = sliding_window_view(block[:, j], lags + 1)  # (stop - start - lags, lags + 1)
        ok = ~np.isnan(w).any(axis=1)
        if ok.any():
            X.append(w[ok, :lags])
            y.append(w[ok, lags])
            starts.append(start + np.flatnonzero(ok))
            stocks.append(np.full(ok.sum(), j))
    X, y = np.concatenate(X), np.concatenate(y)
    starts, stocks = np.concatenate(starts), np.concatenate(stocks)
    order = np.lexsort((stocks, starts))
    return X[order], y[order], starts[order], stocks[order]


def clip_thresholds(X_train, y_train, clip=CLIP):
    """One (lower, upper) pair from pooled training percentiles of X and of y."""
    lo = min(np.percentile(X_train, clip), np.percentile(y_train, clip))
    hi = max(np.percentile(X_train, 100 - clip), np.percentile(y_train, 100 - clip))
    return lo, hi


def in_bounds(X, y, lo, hi):
    """Keep a sample only if all its lags and its target lie in [lo, hi]."""
    return ((X >= lo) & (X <= hi)).all(axis=1) & (y >= lo) & (y <= hi)


def fit_scaler(*pieces):
    """Mean and std (ddof 0, as StandardScaler) per column over the pieces stacked."""
    n = sum(len(p) for p in pieces)
    mean = sum(p.sum(axis=0) for p in pieces) / n
    var = sum(((p - mean) ** 2).sum(axis=0) for p in pieces) / n
    std = np.sqrt(var)
    return mean, np.where(std == 0, 1.0, std)


def log_standardize(a, mean, std):
    """In place: a <- (log(a) - mean) / std."""
    np.log(a, out=a)
    a -= mean
    a /= std
    return a


def fit_ols(pieces):
    """OLS of y on [1, X] from the normal equations accumulated over (X, y) pieces."""
    p = pieces[0][0].shape[1] + 1
    XtX, Xty = np.zeros((p, p)), np.zeros(p)
    for X, y in pieces:
        Z = np.hstack([np.ones((len(X), 1)), X])
        XtX += Z.T @ Z
        Xty += Z.T @ y
    return np.linalg.solve(XtX, Xty)


def predict_ols(beta, X):
    return beta[0] + X @ beta[1:]


def nmse(y, y_hat):
    return float(np.mean((y - y_hat) ** 2) / np.var(y))


def build(V, lags=LAGS, clip=CLIP):
    """Steps 1-3. Returns the split bounds, thresholds, and clipped raw samples per split."""
    bounds = split_bounds(len(V))
    raw = {name: make_windows(V, *b, lags=lags) for name, b in zip(("train", "val", "test"), bounds)}
    lo, hi = clip_thresholds(raw["train"][0], raw["train"][1], clip)
    data, counts = {}, {}
    for name, (X, y, starts, stocks) in raw.items():
        keep = in_bounds(X, y, lo, hi)
        counts[name] = (len(y), int(keep.sum()))
        data[name] = dict(X=X[keep], y=y[keep], start=starts[keep], stock=stocks[keep])
    return bounds, (lo, hi), data, counts


def ols_benchmark(data):
    """Steps 4-5 in the benchmark's merged mode: scalers and OLS fit on train+val."""
    tr, va, te = data["train"], data["val"], data["test"]
    for d in (tr, va, te):  # log first, then fit the scalers on the logged values
        np.log(d["X"], out=d["X"])
        np.log(d["y"], out=d["y"])
    mx, sx = fit_scaler(tr["X"], va["X"])
    my, sy = fit_scaler(tr["y"][:, None], va["y"][:, None])
    for d in (tr, va, te):
        d["X"] -= mx
        d["X"] /= sx
        d["y"] = (d["y"] - my[0]) / sy[0]
    beta = fit_ols([(tr["X"], tr["y"]), (va["X"], va["y"])])
    y_trval = np.concatenate([tr["y"], va["y"]])
    pred_trval = np.concatenate([predict_ols(beta, tr["X"]), predict_ols(beta, va["X"])])
    return beta, nmse(y_trval, pred_trval), nmse(te["y"], predict_ols(beta, te["X"]))


def main():
    M = pd.read_parquet(MATRIX_PATH)
    V = M.to_numpy(dtype=np.float64)
    bounds, (lo, hi), data, counts = build(V)
    dates = M.index
    for (name, (n, kept)), (a, b) in zip(counts.items(), bounds):
        print(f"{name:5s}: days {a}-{b - 1} ({dates[a].date()} to {dates[b - 1].date()}), "
              f"{n:,} samples, {kept:,} after clipping ({100 * (1 - kept / n):.1f}% dropped)")
    print(f"clip thresholds on annualized variance: [{lo:.6f}, {hi:.4f}]")
    beta, nmse_trval, nmse_test = ols_benchmark(data)
    print(f"OLS NMSE: train+val {nmse_trval:.4f}, test {nmse_test:.4f} (paper: {PAPER_OLS_NMSE})")
    print(f"OLS weight on the most recent lag {beta[-1]:.3f}, sum of lag weights {beta[1:].sum():.3f}")


if __name__ == "__main__":
    main()
