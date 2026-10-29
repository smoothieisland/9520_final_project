"""Walk-forward cross-validation folds for the volatility panel, replicating Cortesi et al.

Port of WFCVGenerator (src/pipeline/walkforward.py), WFConfig (src/config/config_types.py)
and scale_split / to_float_list / apply_variance_injection (src/pipeline/pipeline_utils.py)
of github.com/FedericoCortesi/finNN_code. Same folds, windows, clipping, scaling and noise;
the data comes from volatility.py instead of their preprocess().

    python src/normalization_and_splits.py      # vol_mlp.yaml settings on data/processed/sp500_daily_clean.parquet

    import normalization_and_splits as wf
    cfg = wf.WFConfig(target_col="var", lags=100, step=1257, scale=True,
                      annualize=True, scale_type="logstandard", clip=0.1)  # vol_mlp.yaml
    gen = wf.WFCVGenerator(cfg, df_long="sp500_daily_clean.parquet")
    for Xtr, ytr, Xv, yv, Xte, yte, *rest in gen.folds():
        ...

Layout, with t = trading-day index from volatility.create_time_index:
  fold f       : train [t0, t0+T_train), val next T_val days, test next T_test days,
                 t0 = f * step; folds stop when the test block would pass the last day
  window (a, b): features = target at t = a..b-1 (feature_0 oldest), y = target at t = b;
                 a window belongs to a split if all of a..b lie inside it
  rows         : one per (window, stock), kept only if the stock has all lags+1 values
"""

import argparse
import ast
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

import volatility

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config (config_types.py)
# ---------------------------------------------------------------------------

@dataclass
class WFConfig:
    """Walk-forward settings. Defaults are theirs; vol_mlp.yaml (the volatility MLP) sets
    target_col="var", lags=100, step=1257, scale=True, annualize=True,
    scale_type="logstandard", clip=0.1."""

    target_col: str = "ret"           # target column for regression
    lookback: int = 0                 # last N lags also returned as extra y columns
    ratio_train: int = 3              # train length = ratio_train * step
    ratio_val: int = 1
    ratio_test: int = 1
    step: int = 251                   # days between fold starts
    lags: int = 20                    # past days used as features
    max_folds: Optional[int] = None   # kept for compatibility; unused, as in theirs
    min_folds: Optional[int] = None   # kept for compatibility; unused, as in theirs
    scale: bool = False
    annualize: bool = False           # only True is available here (volatility.py annualizes)
    portfolios: int = 0               # only 0 is available here
    noise: List[float] = field(default_factory=list)  # Gaussian noise variances (unscaled only)
    scale_type: str = "standard"      # see SCALE_TYPES
    clip: float = 0                   # percent trimmed at each tail, e.g. 0.1 -> [0.1%, 99.9%]

    def __post_init__(self):
        self.T_train = self.ratio_train * self.step
        self.T_val = self.ratio_val * self.step
        self.T_test = self.ratio_test * self.step

        for name in ("ratio_train", "ratio_val", "ratio_test", "step", "lags"):
            v = getattr(self, name)
            if not isinstance(v, int) or v <= 0:
                raise ValueError(f"{name} must be a positive integer, got {v}")
        if not isinstance(self.lookback, int) or self.lookback < 0:
            raise ValueError(f"lookback must be a non-negative integer, got {self.lookback}")
        if float(self.clip) < 0:
            raise ValueError(f"clip must be non-negative, got {self.clip}")
        if self.lookback >= self.lags:
            raise ValueError(f"lags must be longer than lookback, got {self.lags} and {self.lookback}")

    def summary(self):
        return (f"WFConfig(train={self.T_train}d, val={self.T_val}d, test={self.T_test}d, "
                f"lags={self.lags}, step={self.step}, max_folds={self.max_folds})")


# ---------------------------------------------------------------------------
# Scaling and noise (pipeline_utils.py)
# ---------------------------------------------------------------------------

# scale_type -> transform applied before the scaler (None = none). Types ending in
# "standard" then apply StandardScaler, "robust" applies RobustScaler, the rest no scaler.
SCALE_TYPES = {
    "standard": None, "robust": None,
    "asinh": np.arcsinh, "log": np.log, "log1p": np.log1p,
    "asinhstandard": np.arcsinh, "logstandard": np.log, "log1pstandard": np.log1p,
    "sqrtstandard": lambda a: np.sqrt(1 + a),
}


def _new_scaler(scale_type):
    if scale_type == "robust":
        return RobustScaler(quantile_range=(25, 75))
    if scale_type.endswith("standard"):
        return StandardScaler()  # theirs: copy=False, see scale_split
    return None


def _scale(train, others, scale_type, column):
    """Fit on train, apply to train and others. Returns (train, others, scaler or None).

    column=True treats the array as one variable (their y): reshape to one column and
    flatten the result, so a scaled y comes back 1-D while an unscaled one keeps its shape.
    """
    pre = SCALE_TYPES[scale_type]
    if pre is not None:
        train, others = pre(train), [pre(o) for o in others]
    scaler = _new_scaler(scale_type)
    if scaler is None:
        return train, others, None
    if column:
        train = scaler.fit_transform(train.reshape(-1, 1)).ravel()
        others = [scaler.transform(o.reshape(-1, 1)).ravel() for o in others]
    else:
        train = scaler.fit_transform(train)
        others = [scaler.transform(o) for o in others]
    return train, others, scaler


def scale_split(Xtr, ytr, Xv, yv, Xte, yte, scale_type="standard", merge=False, dtype=np.float64):
    """Scale X and y on train, and (merge=True) also on train+val with test rescaled.

    Returns (Xtr, ytr, Xv, yv, Xte, yte), plus with merge=True
    (Xtr_val, ytr_val, Xte_merged, yte_merged, X_scaler, y_scaler, X_scaler_merged, y_scaler_merged).

    Inputs are never modified. Theirs used StandardScaler(copy=False), which for
    scale_type="standard" scales the inputs in place, so the merged scaler was fit on
    already-scaled data and Xte/yte came back scaled twice; but only when the arrays are
    writable, which depends on the pandas version (pandas 3 hands back read-only arrays and
    sklearn then copies). Here every scaler works on copies, matching their pandas-3
    behavior on any version. Types with a transform first (e.g. logstandard) were never
    affected.
    """
    for name, arr in (("Xtr", Xtr), ("Xv", Xv), ("Xte", Xte), ("ytr", ytr), ("yv", yv), ("yte", yte)):
        if arr is None:
            raise ValueError(f"{name} is None, expected ndarray.")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains NaN or Inf values.")
    scale_type = scale_type.lower()
    if scale_type not in SCALE_TYPES:
        raise ValueError(f"Unknown scale_type: {scale_type}")

    Xtr_s, (Xv_s, Xte_s), X_scaler = _scale(Xtr, [Xv, Xte], scale_type, column=False)
    ytr_s, (yv_s, yte_s), y_scaler = _scale(ytr, [yv, yte], scale_type, column=True)
    out = [a.astype(dtype, copy=False) for a in (Xtr_s, ytr_s, Xv_s, yv_s, Xte_s, yte_s)]
    if not merge:
        return tuple(out)

    Xtr_val = np.concatenate([Xtr, Xv], axis=0)
    ytr_val = np.concatenate([ytr, yv], axis=0)
    Xtr_val_s, (Xte_m,), X_scaler_m = _scale(Xtr_val, [Xte], scale_type, column=False)
    ytr_val_s, (yte_m,), y_scaler_m = _scale(ytr_val, [yte], scale_type, column=True)
    merged = [a.astype(dtype, copy=False) for a in (Xtr_val_s, ytr_val_s, Xte_m, yte_m)]
    return (*out, *merged, X_scaler, y_scaler, X_scaler_m, y_scaler_m)


def to_float_list(x):
    """Normalize x into list[float]. Accepts numbers, strings like "0.1" or "[0.1, 0.2]",
    and (nested) iterables of those."""
    if isinstance(x, str):
        s = x.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
            x = ast.literal_eval(s)
        else:
            return [float(s)]
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, Iterable):
        return [v for item in x for v in to_float_list(item)]
    return [float(x)]


def apply_variance_injection(arrays, variances):
    """For each array, stack one copy per variance: the array itself for variance 0, else the
    array plus N(0, variance) noise. Uses numpy's global RNG, as in theirs (seed it with
    np.random.seed for reproducible noise)."""
    out = []
    for arr in arrays:
        pieces = []
        for var in to_float_list(variances):
            if var <= 1e-9:
                pieces.append(arr.copy())
            else:
                pieces.append(arr + np.random.normal(0.0, np.sqrt(var), size=arr.shape))
        out.append(np.concatenate(pieces, axis=0))
    return out


# ---------------------------------------------------------------------------
# Walk-forward generator (walkforward.py)
# ---------------------------------------------------------------------------

class WFCVGenerator:
    """Builds every (window, stock) row once, then slices it into walk-forward folds.

    df_long: None runs volatility.preprocess() on the raw CRSP file; a str or Path reads
    a parquet (relative names are looked up in data/processed/ if not found as given,
    e.g. "sp500_daily_clean.parquet"); a DataFrame is used as is. It needs columns
    time_col, config.target_col and id_col.
    """

    def __init__(self, config: WFConfig, id_col="permno", df_long=None, time_col="t",
                 keep_id_col=False):
        self.config = config
        log.debug(config.summary())

        self.scale = bool(config.scale)
        self.scale_type = config.scale_type.lower() if config.scale_type is not None else None
        if self.scale and self.scale_type is None:
            self.scale_type = "standard"

        self.id_col, self.time_col = id_col, time_col
        self.keep_id_col = keep_id_col
        self.target_col = config.target_col

        self.df = self._load_df(df_long)
        self.T = self.df[self.time_col].nunique()
        self.stamps_and_windows_array = self._make_windows()
        self.df_master = self._build_master_df()

    def _load_df(self, df_long):
        cols = [self.time_col, self.target_col, self.id_col]
        if df_long is None:
            if not self.config.annualize or self.config.portfolios:
                raise NotImplementedError("volatility.preprocess supports annualize=True, portfolios=0 only")
            df = volatility.preprocess()
        elif isinstance(df_long, (str, Path)):
            path = Path(df_long)
            if not path.exists():
                path = volatility.OUT_DIR / path
            df = pd.read_parquet(path)
        elif isinstance(df_long, pd.DataFrame):
            df = df_long
        else:
            raise TypeError(f"df_long must be None, a path, or a DataFrame, got {type(df_long)}")

        missing = set(cols) - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns: {missing}")

        df = df[cols].copy()
        df[self.time_col] = pd.to_numeric(df[self.time_col], errors="raise", downcast="integer")
        df[self.target_col] = pd.to_numeric(df[self.target_col], errors="raise")
        if not pd.api.types.is_integer_dtype(df[self.id_col]):
            df[self.id_col] = pd.to_numeric(df[self.id_col], errors="raise", downcast="integer")
        return df

    def _walk_forward(self):
        """[train, val, test] slices of t for each fold."""
        c = self.config
        result, t0 = [], 0
        while t0 + c.T_train + c.T_val + c.T_test <= self.T:
            b = t0 + c.T_train
            result.append([slice(t0, b), slice(b, b + c.T_val), slice(b + c.T_val, b + c.T_val + c.T_test)])
            t0 += c.step
        self.folds_count = len(result)
        if self.folds_count == 0:
            raise ValueError(f"No folds: train + val + test = {c.T_train} + {c.T_val} + {c.T_test} "
                             f"exceeds the {self.T} days available.")
        return result

    def _make_windows(self):
        """(train_stamps, train_windows, val_stamps, val_windows, test_stamps, test_windows,
        all_windows). Each *_windows is a list per fold of (a, a + lags) tuples."""
        L = self.config.lags
        out = {"train": ([], []), "val": ([], []), "test": ([], [])}
        for fold in self._walk_forward():
            for name, sl in zip(out, fold):
                stamps, windows = out[name]
                stamps.append(sl)
                windows.append([(sl.start + i, sl.start + i + L) for i in range(sl.stop - sl.start - L)])
        all_windows = [(i, i + L) for i in range(self.T - L)]
        return (*out["train"], *out["val"], *out["test"], all_windows)

    def _build_master_df(self):
        """One row per (window, stock) with no missing value in the window:
        feature_0..feature_{lags-1}, [lookback_*], y, window [, id_col]."""
        L, lookback = self.config.lags, self.config.lookback
        if self.df.duplicated([self.id_col, self.time_col]).any():
            raise ValueError(f"Duplicate ({self.id_col}, {self.time_col}) rows before pivot.")

        # wide matrix: rows = stocks, columns = t
        W = self.df.pivot(index=self.id_col, columns=self.time_col, values=self.target_col).sort_index(axis=1)
        col_index = W.columns
        V = W.to_numpy(dtype="float64")
        ids = W.index.to_numpy()
        out_cols = [f"feature_{i}" for i in range(L)] + ["y"]

        frames = []
        for a, b in self.stamps_and_windows_array[6]:
            pos = col_index.get_indexer(np.arange(a, b + 1))
            if (pos < 0).any():          # a day in the window has no rows at all
                continue
            block = V[:, pos]
            ok = ~np.isnan(block).any(axis=1)
            if not ok.any():
                continue
            df_block = pd.DataFrame(block[ok], columns=out_cols)
            if self.keep_id_col:
                df_block.insert(0, self.id_col, ids[ok])
            df_block["window"] = [(a, b)] * len(df_block)
            frames.append(df_block)
        df_base = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=out_cols)

        if lookback > 0:
            # lookback_j = the last `lookback` features, returned with y as targets
            lookback_cols = [f"lookback_{i}" for i in range(lookback)]
            df_base[lookback_cols] = df_base[[f"feature_{i}" for i in range(L - lookback, L)]].to_numpy()
            final_cols = out_cols[:-1] + lookback_cols + ["y", "window"]
            if self.keep_id_col:
                final_cols.append(self.id_col)  # theirs did `+ self.id_col` (a str), which raises
            df_base = df_base[final_cols]
        return df_base

    def obtain_datasets_fold(self, fold, df_master=None):
        """(df_train, df_val, df_test, window_train, window_val, window_test) for one fold.
        df_master defaults to self.df_master; it needs columns feature_*, y, window."""
        if not 0 <= fold < self.folds_count:
            raise IndexError(f"Fold {fold} out of range [0, {self.folds_count - 1}].")
        _, train_w, _, val_w, _, test_w, _ = self.stamps_and_windows_array

        base = df_master if df_master is not None else self.df_master
        missing = {"y", "window"} - set(base.columns)
        if missing:
            raise KeyError(f"Provided DataFrame missing required columns: {missing}")
        base = self._normalize_window_col(base)  # returns a copy

        splits = []
        for windows in (train_w[fold], val_w[fold], test_w[fold]):
            rows = base[base["window"].isin(windows)]
            splits.append((rows.drop(columns="window"), rows["window"]))
        (df_train, w_train), (df_val, w_val), (df_test, w_test) = splits
        if df_train.empty or df_val.empty or df_test.empty:
            log.warning(f"Fold {fold}: empty split(s). train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
        return df_train, df_val, df_test, w_train, w_val, w_test

    @staticmethod
    def _normalize_window_col(df):
        """Make df["window"] hold (a, b) tuples of ints. Accepts tuples, lists, length-2
        arrays, and strings like "(0, 20)" (e.g. after a CSV round trip)."""
        if "window" not in df.columns:
            raise KeyError("Expected column 'window' in the provided DataFrame.")

        def to_tuple(x):
            if type(x) is tuple and len(x) == 2:
                return (int(x[0]), int(x[1]))
            if isinstance(x, str):
                try:
                    x = ast.literal_eval(x)
                except (ValueError, SyntaxError):
                    pass
            if isinstance(x, (tuple, list, np.ndarray)):
                arr = np.asarray(x).ravel()
                if arr.shape == (2,):
                    return (int(arr[0]), int(arr[1]))
            raise ValueError(f"Unrecognized window value {x!r}; expected (a, b).")

        out = df.copy()
        out["window"] = [to_tuple(v) for v in out["window"].to_numpy()]
        return out

    @staticmethod
    def _numbered_cols(df, prefix):
        """Columns named prefix + integer, in integer order."""
        cols = sorted((c for c in df.columns if c.startswith(prefix)), key=lambda c: int(c[len(prefix):]))
        if not cols:
            raise KeyError(f"No '{prefix}*' columns found.")
        return cols

    def folds(self, df_master=None):
        """Yield, for each fold with no empty split:

            Xtr, ytr, Xv, yv, Xte, yte,
            Xtr_val, ytr_val, Xte_merged, yte_merged,     # train+val merged (for refitting)
            id_tr, id_v, id_te,                            # stock ids, None unless keep_id_col
            window_train, window_val, window_test,         # (a, b) window of each row
            X_scaler, y_scaler, X_scaler_merged, y_scaler_merged   # None unless scaled

        Order of operations per fold, as in theirs:
          1. clip (if clip > 0): thresholds are the clip and 100 - clip percentiles of the
             training X and y values (lower = min of the two lows, upper = max of the two
             highs); a row in any split is dropped if any X or y value falls outside.
          2. scale (if scale): scale_split(..., merge=True), fit on train and on train+val.
          3. otherwise, add noise copies (if noise): one stacked copy of every X per
             variance, with the targets repeated to match.
        y is 2-D (rows, lookback + 1) unless scaled, in which case scale_split flattens it.
        """
        base = self._normalize_window_col(df_master if df_master is not None else self.df_master)
        feat_cols = self._numbered_cols(base, "feature_")
        output_cols = (self._numbered_cols(base, "lookback_") if self.config.lookback > 0 else []) + ["y"]
        clip = self.config.clip

        for fold in range(self.folds_count):
            df_train, df_val, df_test, w_train, w_val, w_test = self.obtain_datasets_fold(fold, df_master=base)
            if df_train.empty or df_val.empty or df_test.empty:
                log.warning(f"Skipping fold {fold} due to empty split.")
                continue

            ids = [d[self.id_col].to_numpy() if self.keep_id_col else None for d in (df_train, df_val, df_test)]
            X = [d[feat_cols].to_numpy(dtype=np.float64) for d in (df_train, df_val, df_test)]
            y = [d[output_cols].to_numpy(dtype=np.float64) for d in (df_train, df_val, df_test)]
            windows = [w_train, w_val, w_test]

            if clip is not None and clip != 0:
                lo = min(np.percentile(X[0], clip), np.percentile(y[0], clip))
                hi = max(np.percentile(X[0], 100 - clip), np.percentile(y[0], 100 - clip))
                for i in range(3):
                    keep = (((X[i] >= lo) & (X[i] <= hi)).all(axis=1)
                            & ((y[i] >= lo) & (y[i] <= hi)).all(axis=1))
                    X[i], y[i], windows[i] = X[i][keep], y[i][keep], windows[i][keep]
                    if self.keep_id_col:
                        ids[i] = ids[i][keep]
            log.debug(f"Fold {fold}: train={len(X[0])}, val={len(X[1])}, test={len(X[2])}")

            (Xtr, Xv, Xte), (ytr, yv, yte) = X, y
            if self.scale:
                (Xtr, ytr, Xv, yv, Xte, yte, Xtr_val, ytr_val, Xte_merged, yte_merged,
                 X_scaler, y_scaler, X_scaler_merged, y_scaler_merged) = scale_split(
                    Xtr, ytr, Xv, yv, Xte, yte, scale_type=self.scale_type, merge=True)
            else:
                Xtr_val, ytr_val = np.concatenate([Xtr, Xv]), np.concatenate([ytr, yv])
                Xte_merged, yte_merged = Xte.copy(), yte.copy()
                X_scaler = y_scaler = X_scaler_merged = y_scaler_merged = None

                noise = to_float_list(self.config.noise)
                if noise:
                    log.info(f"Applying noise {noise}")
                    Xtr, Xv, Xte, Xtr_val, Xte_merged = apply_variance_injection(
                        [Xtr, Xv, Xte, Xtr_val, Xte_merged], variances=noise)
                    n = len(noise)
                    ytr, yv, yte, ytr_val, yte_merged = (np.concatenate([a] * n) for a in
                                                         (ytr, yv, yte, ytr_val, yte_merged))

            yield (Xtr, ytr, Xv, yv, Xte, yte, Xtr_val, ytr_val, Xte_merged, yte_merged,
                   *ids, *windows, X_scaler, y_scaler, X_scaler_merged, y_scaler_merged)


# Their config/yaml_configs/vol_mlp.yaml (walkforward block)
VOL_MLP = dict(target_col="var", lookback=0, step=1257, ratio_train=3, ratio_val=1, ratio_test=1,
               lags=100, scale=True, annualize=True, scale_type="logstandard", clip=0.1)


def main():
    """Build the folds for vol_mlp.yaml and print their sizes."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sp500_daily_clean.parquet", help="output of volatility.py")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = WFConfig(**VOL_MLP)
    g = WFCVGenerator(cfg, df_long=args.data)
    print(f"{cfg.summary()}: {g.T} days, {g.folds_count} fold(s), {len(g.df_master):,} (window, stock) rows")
    for fold, (Xtr, ytr, Xv, yv, Xte, yte, *_) in enumerate(g.folds()):
        print(f"fold {fold}: X train {Xtr.shape}, val {Xv.shape}, test {Xte.shape}; y train {ytr.shape}")


if __name__ == "__main__":
    main()
