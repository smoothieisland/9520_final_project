"""Closed-form and no-fit volatility baselines on the S&P 500 walk-forward split.

    python src/baselines_walkforward.py      # reads data/processed/sp500_daily_clean.parquet (volatility.py)

Data: the vol_mlp.yaml split from normalization_and_splits.py (100 lags, 3:1:1, clip 0.1,
logstandard), with permno kept and each row's date = the date of its target day t.

Protocol (the grid's, the default): models are fit on train only; settings (ridge lambda)
are chosen on val; val and test are both predicted from the train fit, with every split
standardized by the train scalers. This matches how the grid fits its baselines and
networks (no refit). --refit gives the paper's protocol instead: refit on train+val with
the chosen settings and predict test (Xte_merged, train+val scalers).

Spaces. logstandard gives each lag column its own mean/sd and y its own scaler. All
predictions are in the row's standardized y space (the scaler is saved per split in
baseline_<method>.json), so NMSE = MSE / Var(y) is comparable to the neural nets. No-fit
methods average lags in log variance space, then map into that y space. to_variance()
undoes the scaling.

Writes per-row predictions to data/processed/predictions/ (git-ignored: y and the
predictions are per stock and day, derived from licensed CRSP data):
  baseline_<method>.parquet      one row per (split, date, permno); columns COLUMNS
and summaries, which hold no per-stock data and are committed, to volatility_predictions/:
  baseline_metrics.csv           the printed table
  baseline_<method>.json         y scaler mean/std per split, plus the chosen lambda for ridge
  baseline_coefficients.csv      OLS and HAR coefficients (train fit; with --refit also train+val)
"""

import argparse
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

import normalization_and_splits as nas
import volatility

DATA_PATH = volatility.OUT_DIR / "sp500_daily_clean.parquet"
PRED_DIR = volatility.OUT_DIR / "predictions"                 # per-row, git-ignored
RESULTS_DIR = volatility.ROOT / "volatility_predictions"        # summaries, committed
COLUMNS = ["date", "permno", "t", "split", "y", "pred", "method", "model", "optimizer", "loss", "seed"]

EWMA_LAMBDA = 0.94
HAR_DAYS = {"daily": 1, "weekly": 5, "monthly": 22}
# Ridge grid. Its penalty competes with X'X, whose diagonal is about n (~1.7M rows of
# standardized lags), so the grid runs past 1e4 to reach values that actually shrink.
RIDGE_LAMBDAS = np.logspace(-2, 7, 19)

# One part of the data: standardized X and y, and the scalers that standardized them.
Part = namedtuple("Part", "X y X_scaler y_scaler")


# ---------------------------------------------------------------------------
# Scaling helpers
# ---------------------------------------------------------------------------

def to_log(X, X_scaler, last=None):
    """Standardized lags -> log variance (undo the per-column z-score). last=k: only the
    k most recent lags (the last k columns)."""
    k = X.shape[1] if last is None else last
    return X[:, -k:] * X_scaler.scale_[-k:] + X_scaler.mean_[-k:]


def log_to_z(v, y_scaler):
    """Log variance -> standardized y space."""
    return (v - y_scaler.mean_[0]) / y_scaler.scale_[0]


def z_to_log(z, y_scaler):
    return z * y_scaler.scale_[0] + y_scaler.mean_[0]


def to_variance(z, mean, std):
    """Standardized log variance -> annualized variance: undo the z-score, then exp.
    mean/std are the y scaler's, as saved in baseline_<method>.json for each split."""
    return np.exp(np.asarray(z) * std + mean)


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------

def with_const(X):
    return np.column_stack([np.ones(len(X)), X])


def predict(coef, X):
    """coef = [intercept, slopes...]."""
    return coef[0] + X @ coef[1:]


def gram(X, y, chunk=200_000):
    """[1 X]'[1 X] and [1 X]'y, accumulated over row chunks to keep memory small."""
    G = np.zeros((X.shape[1] + 1, X.shape[1] + 1))
    b = np.zeros(X.shape[1] + 1)
    for i in range(0, len(X), chunk):
        A = with_const(X[i:i + chunk])
        G += A.T @ A
        b += A.T @ y[i:i + chunk]
    return G, b


def ols_lstsq(X, y):
    return np.linalg.lstsq(with_const(X), y, rcond=None)[0]


def ols_normal(X, y, chunk=200_000):
    G, b = gram(X, y, chunk)
    return np.linalg.solve(G, b)


def ridge_from_gram(G, b, lam):
    """Ridge with an unpenalized intercept: beta = (Xc'Xc + lam I)^-1 Xc'yc on centered
    X and y, intercept = mean(y) - mean(X) beta. The centered sums come from G and b."""
    n, sx, sy = G[0, 0], G[0, 1:], b[0]
    Sxx = G[1:, 1:] - np.outer(sx, sx) / n
    Sxy = b[1:] - sx * sy / n
    beta = np.linalg.solve(Sxx + lam * np.eye(len(Sxx)), Sxy)
    return np.concatenate([[(sy - sx @ beta) / n], beta])


# ---------------------------------------------------------------------------
# Methods: each takes the parts {"train", "val", "train_val", "test"} and returns
# ({"val": pred, "test": pred}, info). Val predictions come from the "train" fit, test
# predictions from the "train_val" fit, which is the train fit itself unless refit=True.
# ---------------------------------------------------------------------------

def rolling_mean(parts):
    """Mean of all lags, in log variance."""
    return {s: log_to_z(to_log(parts[s].X, parts[s].X_scaler).mean(axis=1), parts[s].y_scaler)
            for s in ("val", "test")}, {}


def persistence(parts):
    """The most recent lag (feature_99), in log variance."""
    return {s: log_to_z(to_log(parts[s].X, parts[s].X_scaler, last=1)[:, 0], parts[s].y_scaler)
            for s in ("val", "test")}, {}


def mean_22(parts):
    """Mean of the last 22 lags (about one month), in log variance."""
    return {s: log_to_z(to_log(parts[s].X, parts[s].X_scaler, last=22).mean(axis=1), parts[s].y_scaler)
            for s in ("val", "test")}, {}


def ewma_weights(n_lags, lam=EWMA_LAMBDA):
    """Weight lam^j on the lag j days before the most recent one, normalized to sum to 1.
    Columns run oldest -> newest, so the last column (j = 0) gets the most weight."""
    w = lam ** np.arange(n_lags)[::-1]
    return w / w.sum()


def ewma(parts, lam=EWMA_LAMBDA):
    w = ewma_weights(parts["val"].X.shape[1], lam)
    return {s: log_to_z(to_log(parts[s].X, parts[s].X_scaler) @ w, parts[s].y_scaler)
            for s in ("val", "test")}, {"lambda": lam}


def oracle(parts):
    """pred = y. Sanity check only."""
    return {s: parts[s].y.copy() for s in ("val", "test")}, {}


def ols(parts):
    """OLS on all lags plus intercept, in standardized space."""
    coef = {fit: ols_lstsq(parts[fit].X, parts[fit].y) for fit in ("train", "train_val")}
    preds = {"val": predict(coef["train"], parts["val"].X), "test": predict(coef["train_val"], parts["test"].X)}
    return preds, {"coef": coef}


def ridge(parts, lambdas=RIDGE_LAMBDAS):
    """Ridge on all lags (intercept unpenalized); lambda chosen by val MSE."""
    G, b = gram(parts["train"].X, parts["train"].y)
    val_mse = [mse(predict(ridge_from_gram(G, b, lam), parts["val"].X), parts["val"].y) for lam in lambdas]
    i = int(np.argmin(val_mse))
    coef_train = ridge_from_gram(G, b, lambdas[i])
    coef_tv = ridge_from_gram(*gram(parts["train_val"].X, parts["train_val"].y), lambdas[i])
    preds = {"val": predict(coef_train, parts["val"].X), "test": predict(coef_tv, parts["test"].X)}
    return preds, {"lambda": float(lambdas[i]), "lambda_at_grid_edge": i in (0, len(lambdas) - 1),
                   "val_mse_by_lambda": dict(zip(map(float, lambdas), val_mse))}


def har_features(log_lags):
    """(rows, lags) log variance, oldest -> newest -> (rows, 3): the log of the average
    variance over the last 1 (daily), 5 (weekly) and 22 (monthly) days, as in the grid."""
    return np.column_stack([np.log(np.exp(log_lags[:, -d:]).mean(axis=1)) for d in HAR_DAYS.values()])


def har(parts):
    """HAR (Corsi 2009, in logs): OLS of log variance on the log average variance over the
    last 1, 5 and 22 days, plus intercept. Fit in log space so the coefficients are the
    usual HAR ones."""
    k = max(HAR_DAYS.values())
    F = {s: har_features(to_log(p.X, p.X_scaler, last=k)) for s, p in parts.items()}
    coef = {fit: ols_lstsq(F[fit], z_to_log(parts[fit].y, parts[fit].y_scaler)) for fit in ("train", "train_val")}
    preds = {"val": log_to_z(predict(coef["train"], F["val"]), parts["val"].y_scaler),
             "test": log_to_z(predict(coef["train_val"], F["test"]), parts["test"].y_scaler)}
    return preds, {"coef": coef}


# name -> (function, model, optimizer, loss), for the shared prediction columns
METHODS = {
    "rolling_mean": (rolling_mean, "rolling_mean", "none", "none"),
    "persistence": (persistence, "persistence", "none", "none"),
    "mean_22": (mean_22, "rolling_mean_22", "none", "none"),
    "ewma": (ewma, "ewma", "none", "none"),
    "oracle": (oracle, "oracle", "none", "none"),
    "ols": (ols, "linear", "closed_form", "mse"),
    "ridge": (ridge, "linear", "closed_form", "mse_l2"),
    "har": (har, "har", "closed_form", "mse"),
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mse(pred, y):
    return float(np.mean((pred - y) ** 2))


def nmse(pred, y):
    """MSE / Var(y) on the same scaled target (= 1 - R^2)."""
    return mse(pred, y) / float(np.var(y))


def daily_rank_corr(pred, y, date):
    """Mean over dates of the cross-sectional Spearman correlation between pred and y."""
    d = np.asarray(date)
    r = pd.DataFrame({"pred": pred, "y": y}).groupby(d).rank()   # ranks within each date
    r = r - r.groupby(d).transform("mean")
    num = (r["pred"] * r["y"]).groupby(d).sum()
    den = np.sqrt((r["pred"] ** 2).groupby(d).sum() * (r["y"] ** 2).groupby(d).sum())
    return float((num / den.replace(0, np.nan)).mean())   # dates with a constant side are skipped


# ---------------------------------------------------------------------------
# Data and output
# ---------------------------------------------------------------------------

def load_split(data_path=DATA_PATH, wf_settings=nas.VOL_MLP, refit=False):
    """The fold's parts, and for val and test the row ids (date, permno, t).

    refit=False (the grid's protocol): "train_val" is the train part itself, so test is
    predicted from the train fit, and test uses the train scalers (Xte, yte).
    refit=True (the paper's): "train_val" and test use the train+val scalers."""
    gen = nas.WFCVGenerator(nas.WFConfig(**wf_settings), df_long=str(data_path), keep_id_col=True)
    if gen.folds_count != 1:
        raise ValueError(f"expected 1 fold (the paper's split), got {gen.folds_count}")
    folds = gen.folds()
    (Xtr, ytr, Xv, yv, Xte, yte, Xtv, ytv, Xte_m, yte_m, _, id_v, id_te,
     _, w_v, w_te, X_sc, y_sc, X_sc_m, y_sc_m) = next(folds)
    folds.close()
    del gen, folds

    parts = {"train": Part(Xtr, ytr, X_sc, y_sc), "val": Part(Xv, yv, X_sc, y_sc)}
    if refit:
        parts["train_val"], parts["test"] = Part(Xtv, ytv, X_sc_m, y_sc_m), Part(Xte_m, yte_m, X_sc_m, y_sc_m)
    else:
        parts["train_val"], parts["test"] = parts["train"], Part(Xte, yte, X_sc, y_sc)
        del Xtv, ytv, Xte_m, yte_m

    # each row's target day is t = b of its window (a, b); map it to a date
    path = Path(data_path) if Path(data_path).exists() else volatility.OUT_DIR / data_path
    t_to_date = pd.read_parquet(path, columns=["t", "date"]).drop_duplicates("t").set_index("t")["date"]
    ids = {}
    for s, permno, windows in (("val", id_v, w_v), ("test", id_te, w_te)):
        t = np.array([w[1] for w in windows], dtype=np.int64)
        ids[s] = pd.DataFrame({"date": t_to_date.loc[t].to_numpy(), "permno": permno, "t": t})
    return parts, ids


def write_predictions(name, preds, info, parts, ids, out_dir, results_dir):
    _, model, optimizer, loss = METHODS[name]
    frames = []
    for s in ("val", "test"):
        df = ids[s].copy()
        df["split"] = s
        df["y"] = parts[s].y
        df["pred"] = preds[s]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["method"], df["model"], df["optimizer"], df["loss"] = name, model, optimizer, loss
    df["seed"] = pd.array([pd.NA] * len(df), dtype="Int64")   # deterministic: no seed
    df[COLUMNS].to_parquet(out_dir / f"baseline_{name}.parquet", index=False)

    meta = {"method": name,
            "y_scaler": {s: {"mean": float(parts[s].y_scaler.mean_[0]), "std": float(parts[s].y_scaler.scale_[0]),
                             "fit_on": "train" if parts[s].y_scaler is parts["train"].y_scaler else "train_val"}
                         for s in ("val", "test")},
            "test_predicted_from": "train fit" if parts["train_val"] is parts["train"] else "train+val refit"}
    meta.update({k: v for k, v in info.items() if k != "coef"})
    (results_dir / f"baseline_{name}.json").write_text(json.dumps(meta, indent=1))


def run(data_path=DATA_PATH, out_dir=PRED_DIR, wf_settings=nas.VOL_MLP, results_dir=RESULTS_DIR, refit=False):
    parts, ids = load_split(data_path, wf_settings, refit)
    out_dir, results_dir = Path(out_dir), Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"rows: train {len(parts['train'].y):,}, val {len(parts['val'].y):,}, test {len(parts['test'].y):,}")

    results, coefs = [], []
    for name, (fn, *_) in METHODS.items():
        preds, info = fn(parts)
        write_predictions(name, preds, info, parts, ids, out_dir, results_dir)
        y_v, y_te = parts["val"].y, parts["test"].y
        results.append({"method": name, "val_nmse": nmse(preds["val"], y_v), "test_nmse": nmse(preds["test"], y_te),
                        "test_mse": mse(preds["test"], y_te),
                        "test_rank_corr": daily_rank_corr(preds["test"], y_te, ids["test"]["date"]),
                        "lambda": info.get("lambda") if name == "ridge" else None})
        terms = (["intercept"] + [f"feature_{i}" for i in range(parts["val"].X.shape[1])] if name == "ols"
                 else ["intercept", *HAR_DAYS] if name == "har" else [])
        for fit, c in info.get("coef", {}).items():
            if fit == "train_val" and not refit:
                continue   # same as the train fit
            coefs += [{"method": name, "fit_on": fit, "term": term, "coef": float(v)} for term, v in zip(terms, c)]
        if name == "ridge" and info["lambda_at_grid_edge"]:
            print(f"warning: ridge lambda {info['lambda']:g} is at the edge of the grid")

    pd.DataFrame(coefs).to_csv(results_dir / "baseline_coefficients.csv", index=False)
    table = pd.DataFrame(results).set_index("method")
    table.to_csv(results_dir / "baseline_metrics.csv")

    # checks on the real data
    oracle_row = table.loc["oracle"]
    assert oracle_row["test_nmse"] == 0 and np.isclose(oracle_row["test_rank_corr"], 1), oracle_row
    diff = np.abs(ols_lstsq(parts["train"].X, parts["train"].y) - ols_normal(parts["train"].X, parts["train"].y)).max()
    print(f"OLS lstsq vs normal equations (train fit): max |coef difference| = {diff:.1e}")
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH, help="output of volatility.py")
    ap.add_argument("--out", type=Path, default=PRED_DIR, help="per-row predictions (git-ignored)")
    ap.add_argument("--results", type=Path, default=RESULTS_DIR, help="summaries (committed)")
    ap.add_argument("--refit", action="store_true", help="paper's protocol: refit on train+val for test")
    args = ap.parse_args()

    table = run(args.data, args.out, results_dir=args.results, refit=args.refit)
    print(f"protocol: {'refit on train+val for test (paper)' if args.refit else 'train-only fit for val and test (grid)'}")
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\ntest metrics in standardized log variance; NMSE = MSE / Var(y_test); rank corr = mean daily Spearman")
    print(table.to_string(na_rep=""))
    print(f"\nwrote per-row predictions to {args.out}")
    print(f"wrote metrics, scalers and coefficients to {args.results}")


if __name__ == "__main__":
    main()
