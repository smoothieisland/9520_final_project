"""Daily decision panel for volatility forecasting on S&P 500 stocks (updated_plan.tex).

    python src/panel.py --h 21     # needs data/processed/ from src/volatility.py

Builds, from the Garman-Klass variance matrix and daily returns (days x stocks, NaN where
a stock has no row, i.e. is not a member that day):

  winsorize : v clipped to the pooled 0.1/99.9 training percentiles. This replaces the
              paper's sample dropping (windows.py), which keys on the target and would
              remove stocks from the universe using future data. The lower clip also
              makes the few negative Garman-Klass values loggable.
  features  : x_{i,t} = 100 lags of log v, most recent last, z-scored with the pooled
              training mean and std of log v (one scalar each; every lag is the same
              quantity).
  target    : log of the average clipped v over days t+1..t+h that the stock has. A stock
              that leaves the index within the horizon is scored on the days it has.
  mask      : stock i is eligible on day t if it is a member at t with all 100 lags, and
              has at least one target day. The last condition looks ahead by one day of
              index membership only.
  days      : decision days of a split are those whose 100 lags exist and whose h target
              days lie inside the split; lags may reach back into earlier splits.

Splits are the paper's first walk-forward fold (windows.split_bounds).
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import windows

ROOT = Path(__file__).resolve().parent.parent
MATRIX_PATH = ROOT / "data" / "processed" / "gk_var_matrix.parquet"
CLEAN_PATH = ROOT / "data" / "processed" / "sp500_daily_clean.parquet"
LAGS = windows.LAGS   # 100
WINSOR = windows.CLIP  # percent in each tail
SPLITS = ("train", "val", "test")


def load(matrix_path=MATRIX_PATH, clean_path=CLEAN_PATH):
    """(dates, permnos, v, ret): the variance matrix and returns aligned to it (days x stocks)."""
    M = pd.read_parquet(matrix_path)
    r = pd.read_parquet(clean_path, columns=["permno", "date", "ret"])
    R = r.pivot(index="date", columns="permno", values="ret")
    R.columns = R.columns.astype(str)
    R = R.reindex(index=M.index, columns=M.columns)
    return (M.index.to_numpy(), M.columns.to_numpy(),
            M.to_numpy(dtype=np.float64), R.to_numpy(dtype=np.float64))


def _cumsum0(a):
    """Cumulative sum over days with a leading zero row: C[t] = sum of a[:t]."""
    return np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])


class VolData:
    """The panel for one horizon h. All per-day arrays are (days, stocks)."""

    def __init__(self, v, ret, h, dates=None, permnos=None, bounds=None, lags=LAGS, clip=WINSOR):
        T, _ = v.shape
        self.h, self.lags = h, lags
        self.dates, self.permnos, self.ret = dates, permnos, ret
        self.bounds = dict(zip(SPLITS, bounds or windows.split_bounds(T)))
        a, b = self.bounds["train"]
        present = ~np.isnan(v)

        train_v = v[a:b][present[a:b]]
        self.lo, self.hi = np.percentile(train_v, clip), np.percentile(train_v, 100 - clip)
        if self.lo <= 0:
            raise ValueError(f"lower winsorizing threshold {self.lo} is not positive")
        self.vc = np.clip(v, self.lo, self.hi)  # NaN stays NaN
        logv = np.log(self.vc)
        self.mean = float(logv[a:b][present[a:b]].mean())
        self.std = float(logv[a:b][present[a:b]].std())
        self.z = (logv - self.mean) / self.std

        C, K = _cumsum0(np.where(present, self.vc, 0.0)), _cumsum0(present.astype(float))
        self._C, self._K = C, K
        t = np.arange(T)
        hi = np.minimum(t + h + 1, T)
        fut_sum, fut_cnt = C[hi] - C[t + 1], K[hi] - K[t + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            self.log_target = np.where(fut_cnt > 0, np.log(fut_sum / fut_cnt), np.nan)
        lo = np.maximum(t + 1 - lags, 0)
        feat_ok = (K[t + 1] - K[lo]) == lags
        self.mask = feat_ok & (fut_cnt > 0)

    def days(self, split, frac=1.0, stride=1):
        """Decision days of a split; frac keeps the most recent share, stride thins them."""
        a, b = self.bounds[split]
        d = np.arange(max(a, self.lags - 1), b - self.h)
        if frac < 1:
            d = d[int(round(len(d) * (1 - frac))):]
        return d[::stride]

    def features(self, days):
        """(len(days), stocks, lags) z-scored log variance lags, most recent last; 0 if missing."""
        idx = np.asarray(days)[:, None] + np.arange(1 - self.lags, 1)
        return np.nan_to_num(self.z[idx].transpose(0, 2, 1), nan=0.0)

    def target(self, days):
        """Realized log variance over the next h days (NaN where there is no target)."""
        return self.log_target[days]

    def past_log_mean(self, days, w):
        """log of the average clipped v over days t-w+1..t that the stock has."""
        days = np.asarray(days)
        lo = np.maximum(days + 1 - w, 0)
        s = self._C[days + 1] - self._C[lo]
        n = self._K[days + 1] - self._K[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n > 0, np.log(s / n), np.nan)

    def correlation(self, split, **kw):
        """Correlation matrix for the rule on a split (updated_plan.tex): the training split
        uses its own returns; validation and test use the 252 days before they start."""
        a, b = self.bounds[split]
        return correlation(self.ret, a, b, **kw) if split == "train" else \
            correlation(self.ret, max(a - 252, 0), a, **kw)


def correlation(ret, start, stop, min_obs=60, shrink=0.5, floor=1e-3):
    """Return correlations over days [start, stop), shrunk toward constant correlation.

    Each pair's sample correlation (from the days both stocks have, using each stock's own
    mean and std) is averaged with the mean off-diagonal correlation rho with weight
    `shrink`; pairs with fewer than min_obs common days get rho. The result is made
    positive definite by flooring its eigenvalues and rescaled to a unit diagonal.
    Returns (R, rho).
    """
    X = ret[start:stop]
    ok = ~np.isnan(X)
    n = ok.sum(0)
    mu = np.nansum(X, 0) / np.maximum(n, 1)
    sd = np.sqrt(np.nansum((X - mu) ** 2, 0) / np.maximum(n - 1, 1))
    Z = np.where(ok & (sd > 0), (X - mu) / np.where(sd > 0, sd, 1), 0.0)
    O = ok.astype(float)
    cnt = O.T @ O
    C = (Z.T @ Z) / np.maximum(cnt - 1, 1)
    good = cnt >= min_obs
    np.fill_diagonal(good, False)
    rho = float(C[good].mean()) if good.any() else 0.0
    R = np.clip(np.where(good, (1 - shrink) * C + shrink * rho, rho), -1, 1)
    np.fill_diagonal(R, 1.0)
    w, V = np.linalg.eigh(R)
    R = (V * np.maximum(w, floor)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / d[:, None] / d[None, :], rho


PAPER_CACHE = ROOT / "data" / "processed" / "paper_panel_h1.npz"


def build_paper_cache(path=PAPER_CACHE, df_long=CLEAN_PATH, raw=None, **overrides):
    """Run the paper's pipeline (normalization_and_splits.py, vol_mlp.yaml settings) once
    and store what PaperData needs to reproduce its first fold: the (day, stock) rows that
    survive its windowing and clipping in each split, the per-lag scaler fit on train, and
    the clipping thresholds. Checks PaperData against the pipeline's arrays, writes the
    cache to `path` (unless None) and returns it. raw = load() by default; overrides go to
    WFConfig (tests). Needs about 20 GB of memory: run it on a compute node."""
    import normalization_and_splits as wf

    cfg = wf.WFConfig(**{**wf.VOL_MLP, **overrides})
    g = wf.WFCVGenerator(cfg, df_long=df_long, keep_id_col=True)
    # the clipping thresholds folds() computes internally, for the HAR and trailing baselines
    df_train = g.obtain_datasets_fold(0)[0]
    feat = g._numbered_cols(df_train, "feature_")
    Xtr, ytr = df_train[feat].to_numpy(), df_train["y"].to_numpy()
    lo = min(np.percentile(Xtr, cfg.clip), np.percentile(ytr, cfg.clip))
    hi = max(np.percentile(Xtr, 100 - cfg.clip), np.percentile(ytr, 100 - cfg.clip))
    del df_train, Xtr, ytr
    fold = next(g.folds())
    Xs, ys = fold[0:6:2], fold[1:6:2]
    ids, wins, X_scaler, y_scaler = fold[10:13], fold[13:16], fold[16], fold[17]
    out = {"lo": lo, "hi": hi, "x_mean": X_scaler.mean_, "x_std": X_scaler.scale_,
           "y_mean": y_scaler.mean_[0], "y_std": y_scaler.scale_[0]}
    for s, i, w in zip(SPLITS, ids, wins):
        out[f"{s}_permno"] = np.asarray(i, dtype=np.int64)
        out[f"{s}_target_t"] = np.array([b for _, b in w], dtype=np.int64)

    # check that PaperData rebuilds the pipeline's arrays from the cache
    dates, permnos, v, ret = load() if raw is None else raw
    d = PaperData(v, ret, dates, permnos, cache=out, lags=cfg.lags, step=cfg.step)
    col = {int(p): j for j, p in enumerate(permnos)}
    rng = np.random.default_rng(0)
    for s, X, y in zip(SPLITS, Xs, ys):
        rows = rng.choice(len(y), min(len(y), 20000), replace=False)
        t = out[f"{s}_target_t"][rows] - 1
        j = np.array([col[p] for p in out[f"{s}_permno"][rows]])
        x_rebuilt = np.stack([d.features(t[k:k + 1])[0, j[k]] for k in range(len(rows))])
        y_rebuilt = (d.target(t)[np.arange(len(t)), j] - out["y_mean"]) / out["y_std"]
        err = max(np.abs(x_rebuilt - X[rows]).max(), np.abs(y_rebuilt - y[rows]).max())
        print(f"{s}: {len(y):,} rows, {len(np.unique(out[f'{s}_target_t'])):,} days; "
              f"max |rebuilt - pipeline| = {err:.2e}")
        if err > 1e-8:
            raise AssertionError(f"{s}: PaperData does not reproduce the pipeline ({err})")
    if path is not None:
        np.savez(path, **out)
        print(f"wrote {path}")
    return out


class PaperData(VolData):
    """The h = 1 panel of the paper's pipeline (Cortesi et al., finNN_code; ported in
    normalization_and_splits.py), in VolData's interface. Differences from VolData:

      rows     : a (day, stock) is eligible only if its 100 lags and its target all lie
                 inside its split (so val and test lose their first 100 days) and inside
                 the clipping thresholds; rows outside are dropped, not winsorized. On
                 test this keys on the target, i.e. on the day after the decision.
      features : log v z-scored per lag with the train scaler (StandardScaler on the
                 100 columns), not with one pooled mean and std.
      target   : log v of the next day, unclipped (kept rows are inside the thresholds).
    """

    def __init__(self, v, ret, dates=None, permnos=None, cache=PAPER_CACHE, lags=LAGS,
                 step=windows.STEP):
        c = dict(np.load(cache)) if isinstance(cache, (str, Path)) else cache
        T, N = v.shape
        self.h, self.lags = 1, lags
        self.dates, self.permnos, self.ret = dates, permnos, ret
        self.bounds = dict(zip(SPLITS, windows.split_bounds(T, step=step)))
        self.lo, self.hi = float(c["lo"]), float(c["hi"])
        self.x_mean, self.x_std = np.asarray(c["x_mean"]), np.asarray(c["x_std"])
        with np.errstate(divide="ignore", invalid="ignore"):
            self.logv = np.where(v > 0, np.log(np.where(v > 0, v, 1.0)), np.nan)
        self.log_target = np.full((T, N), np.nan)
        self.log_target[:-1] = self.logv[1:]

        col = {int(p): j for j, p in enumerate(permnos)}
        self.mask = np.zeros((T, N), dtype=bool)
        self._days = {}
        for s in SPLITS:
            t = np.asarray(c[f"{s}_target_t"]) - 1   # decision day = last lag day
            self.mask[t, [col[int(p)] for p in c[f"{s}_permno"]]] = True
            self._days[s] = np.unique(t)

        # the baselines read past averages of v; on kept rows clipping changes nothing
        self.vc = np.clip(v, self.lo, self.hi)
        present = ~np.isnan(v)
        self._C = _cumsum0(np.where(present, self.vc, 0.0))
        self._K = _cumsum0(present.astype(float))

    def days(self, split, frac=1.0, stride=1):
        d = self._days[split]
        if frac < 1:
            d = d[int(round(len(d) * (1 - frac))):]
        return d[::stride]

    def features(self, days):
        idx = np.asarray(days)[:, None] + np.arange(1 - self.lags, 1)
        x = (self.logv[idx].transpose(0, 2, 1) - self.x_mean) / self.x_std
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


PIPELINES = ("ours", "paper", "test2025")
_CACHE = {}


def get(h, pipeline="ours", **kw):
    """The panel for horizon h from data/processed/, cached per process (the raw arrays and
    the most recent panel only, about 0.5 GB; run sweeps horizon by horizon). pipeline
    "ours" is VolData; "paper" is PaperData (h = 1 only; build its cache first with
    `python src/panel.py --build-paper`)."""
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}, got {pipeline!r}")
    if pipeline == "test2025":
        import panel_2025
        return panel_2025.get(h)
    if pipeline == "paper" and h != 1:
        raise ValueError("the paper's pipeline forecasts one day ahead only (h = 1)")
    key = (h, pipeline)
    if key not in _CACHE:
        if "raw" not in _CACHE:
            _CACHE["raw"] = load()
        for k in [k for k in _CACHE if k != "raw"]:
            del _CACHE[k]
        dates, permnos, v, ret = _CACHE["raw"]
        _CACHE[key] = (PaperData(v, ret, dates=dates, permnos=permnos, **kw) if pipeline == "paper"
                       else VolData(v, ret, h, dates=dates, permnos=permnos, **kw))
    return _CACHE[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=21)
    ap.add_argument("--pipeline", choices=PIPELINES, default="ours")
    ap.add_argument("--build-paper", action="store_true", help=f"write {PAPER_CACHE.name} and exit")
    args = ap.parse_args()
    if args.build_paper:
        build_paper_cache()
        return
    d = get(args.h, args.pipeline)
    if args.pipeline == "paper":
        print(f"h = 1, paper pipeline: rows kept inside [{d.lo:.5f}, {d.hi:.3f}]")
    else:
        print(f"h = {d.h}: winsorized v to [{d.lo:.5f}, {d.hi:.3f}]; log v mean {d.mean:.3f}, std {d.std:.3f}")
    for split in SPLITS:
        days = d.days(split)
        m = d.mask[days]
        print(f"{split:5s}: {len(days):,} decision days ({str(d.dates[days[0]])[:10]} to "
              f"{str(d.dates[days[-1]])[:10]}), eligible per day min/median/max "
              f"{m.sum(1).min()}/{int(np.median(m.sum(1)))}/{m.sum(1).max()}")
    for split in SPLITS:
        _, rho = d.correlation(split)
        print(f"{split:5s}: mean pairwise return correlation {rho:.3f}")


if __name__ == "__main__":
    main()
