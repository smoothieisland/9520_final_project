"""Daily Garman-Klass variance matrix for S&P 500 stocks, replicating Cortesi et al.

    python src/volatility.py                      # 2000-01-01 to 2024-12-31, as in the paper
    python src/volatility.py --end 2025-12-31     # include 2025

Reads the CRSP v2 daily file (data/raw/crsp/sp500_daily_v2.csv.gz) and follows
src/pipeline/preprocessing.py of github.com/FedericoCortesi/finNN_code step by step
(preprocess with nan_imputation=True, annualize_var=True, portfolios=0, as in
config/yaml_configs/vol_mlp.yaml):

  1. rename v2 columns to the legacy crsp.dsf names their query returns
  2. adjust_for_splits : prices / cfacpr                     (preprocessing.py:24-84)
  3. handle_nans       : fill ret, vol, close/high/low, open (preprocessing.py:87-132)
  4. compute_variance  : Garman-Klass, x252, then dropna     (preprocessing.py:166-190)
  5. create_time_index : t = 0..T-1 over remaining dates     (preprocessing.py:157-163)
  6. pivot to a (days x stocks) matrix of var, empty = no row (walkforward.py:177-182)

Writes to data/processed/ (git-ignored: derived from licensed CRSP data):
  sp500_daily_clean.parquet : long panel after step 5 (permno, date, t, prices, ret, var)
  gk_var_matrix.parquet     : the matrix of step 6, indexed by date, one column per permno
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "crsp" / "sp500_daily_v2.csv.gz"
OUT_DIR = ROOT / "data" / "processed"

# v2 column -> legacy crsp.dsf name used in the paper's query (get_data.ipynb):
# s.permno, s.date, s.ret, s.prc AS close, s.vol, s.openprc AS open,
# s.askhi AS high, s.bidlo AS low, s.cfacpr
V2_TO_LEGACY = {"PERMNO": "permno", "DlyCalDt": "date", "DlyRet": "ret", "DlyPrc": "close",
                "DlyVol": "vol", "DlyOpen": "open", "DlyHigh": "high", "DlyLow": "low",
                "DlyCumFacPr": "cfacpr"}
PRICE_COLS = ("close", "open", "high", "low")
ANN = 252
C2 = 2 * np.log(2) - 1  # 0.3863


def load_crsp(path=RAW_PATH, start="2000-01-01", end="2024-12-31"):
    """Step 1: the paper's columns and date window, with legacy price conventions.

    Legacy prc is the closing trade price, or minus the bid/ask midpoint when there was no
    trade, or 0 when neither exists. v2 keeps the midpoint positive and marks it with
    DlyPrcFlg == 'BA'; we restore the minus sign so the paper's code sees what it saw.
    Zero prices (flag 'DA') are already 0 in v2.
    """
    df = pd.read_csv(path, usecols=[*V2_TO_LEGACY, "DlyPrcFlg"], low_memory=False)
    df = df.rename(columns=V2_TO_LEGACY)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    for c in ("ret", "close", "vol", "open", "high", "low", "cfacpr"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df.pop("DlyPrcFlg").eq("BA"), "close"] *= -1
    return df.reset_index(drop=True)


def adjust_for_splits(df, price_cols=PRICE_COLS):
    """Step 2: divide prices by cfacpr, forward-filled within the stock (missing or 0 -> 1).

    Their factor for volume (cfacshr) is not in the query, so volume is left as is.
    The cfacpr column itself is not filled: rows with missing cfacpr are dropped in step 4.
    """
    out = df.copy()
    fac = (out["cfacpr"].replace(0, np.nan)
           .groupby(out["permno"], sort=False).ffill()
           .fillna(1.0))
    for c in price_cols:
        out[c] = out[c].astype(float) / fac
    return out


def handle_nans(df):
    """Step 3, in the paper's order (preprocessing.py:87-132)."""
    df = adjust_for_splits(df)
    df = df.sort_values(["permno", "date"]).copy()
    g = df.groupby("permno", sort=False)

    df["ret"] = df["ret"].fillna(0.0)
    df["vol"] = df["vol"].fillna(0.0)
    for c in ("close", "low", "high"):
        df[c] = g[c].ffill()

    # open: previous close, then forward fill, then same-day close, then high/low midpoint
    df["open"] = df["open"].fillna(g["close"].shift(1))
    df["open"] = g["open"].ffill()
    missing = df["open"].isna() & df["close"].notna()
    df.loc[missing, "open"] = df.loc[missing, "close"]
    missing = df["open"].isna() & df["high"].notna() & df["low"].notna()
    df.loc[missing, "open"] = 0.5 * (df.loc[missing, "high"] + df.loc[missing, "low"])
    return df


def compute_variance(df, annualize=True):
    """Step 4: var = 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2, x252, then drop rows with any NaN.

    As in the paper's code, a negative close gives NaN (row dropped), a zero close gives
    -inf (kept; their clipping step removes it later), and negative variances are kept.
    """
    df = df.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["var"] = (0.5 * np.log(df["high"] / df["low"]) ** 2
                     - C2 * np.log(df["close"] / df["open"]) ** 2)
    if annualize:
        df["var"] = ANN * df["var"]
    return df.dropna()


def create_time_index(df):
    """Step 5: t = position of the date among all remaining dates (0, 1, ..., T-1)."""
    dates = np.sort(df["date"].unique())
    df = df.copy()
    df["t"] = df["date"].map({d: i for i, d in enumerate(dates)})
    return df


def preprocess(path=RAW_PATH, start="2000-01-01", end="2024-12-31"):
    df = load_crsp(path, start, end)
    df = handle_nans(df)
    df = compute_variance(df, annualize=True)
    return create_time_index(df).reset_index(drop=True)


def to_matrix(df, values="var"):
    """Step 6: rows = trading days (date), columns = permno; empty where the stock has no row."""
    if df.duplicated(["permno", "date"]).any():
        raise ValueError("duplicate (permno, date) rows")
    return df.pivot(index="date", columns="permno", values=values).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path, default=RAW_PATH)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    raw_rows = len(load_crsp(args.path, args.start, args.end))
    df = preprocess(args.path, args.start, args.end)
    V = to_matrix(df)

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "sp500_daily_clean.parquet", index=False)
    V.columns = V.columns.astype(str)  # parquet needs string column names
    V.to_parquet(args.out / "gk_var_matrix.parquet")

    v = df["var"]
    print(f"rows: {raw_rows:,} loaded, {len(df):,} after cleaning ({raw_rows - len(df):,} dropped)")
    print(f"matrix: {V.shape[0]:,} days x {V.shape[1]:,} stocks, {V.notna().to_numpy().mean():.1%} filled")
    print(f"dates: {df['date'].min().date()} to {df['date'].max().date()}, t = 0..{df['t'].max()}")
    print(f"var: median {v[np.isfinite(v)].median():.4f} (vol {np.sqrt(v[np.isfinite(v)].median()):.1%}), "
          f"{(v <= 0).sum()} rows <= 0 ({np.isinf(v).sum()} of them -inf), left for the clipping step")
    print(f"wrote {args.out / 'sp500_daily_clean.parquet'} and {args.out / 'gk_var_matrix.parquet'}")


if __name__ == "__main__":
    main()
