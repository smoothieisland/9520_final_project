"""Portfolio evaluation of volatility predictions under two decision rules.

    python src/evaluate.py            # every *.parquet in data/processed/predictions/

Inputs: per-row prediction files (columns of baselines.COLUMNS; split == "test" rows are
used) and, for each, a scaler JSON with the same name in volatility_predictions/
(y_scaler.test: mean/std of the train+val fit). pred and y are both converted to
annualized variance with baselines.to_variance; y gives realized variance c.

Timing. A row's date is its target day t: y is the Garman-Klass variance from day t's
open/high/low/close, and the features are days t-100 .. t-1 (normalization_and_splits.py).
So the portfolio is formed at the close of day t-1 and earns CRSP ret on day t
(close-to-close; volatility.py fills missing ret with 0). The universe on day t is the
stocks with a test row that day, i.e. what survived the pipeline's 0.1% clipping.

Rules, each day with n stocks:
  topk   : equal weight 1/k on the k lowest predicted variances (ties: lowest permno),
           k = round(n / 5) unless fixed. Regret = mean c of the picks - mean c of the
           true k lowest.
  invvar : w_i proportional to 1 / predicted variance. Regret = sum w^2 c - sum w*^2 c,
           w* proportional to 1 / c (so sum w*^2 c = 1 / sum(1/c)); a diagonal-covariance
           portfolio variance.
Normalized regret = mean regret / mean regret of equal weight on all n stocks under the
same formula: 0 = oracle, 1 = no better than ignoring the forecast.

Turnover_t = 0.5 sum |w_t - w_{t-}|, w_{t-} = the previous day's weights drifted by that
day's returns and renormalized; stocks leaving the universe count as sold. The first test
day (building the portfolio from cash) has no turnover and is left out of its mean.
Net returns subtract cost_bps / 1e4 * turnover_t on day t. Sharpe uses no risk-free rate.

Writes to portfolio_results/:
  baseline_portfolio_metrics.csv   the summary table (aggregate only; committed)
  run_info.json                    settings, floors, test days, stocks per day
  daily/<method>_<rule>.parquet    date, ret, turnover, regret (git-ignored)
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import baselines
import volatility

PRED_DIR = baselines.PRED_DIR
SCALER_DIR = baselines.RESULTS_DIR
DATA_PATH = baselines.DATA_PATH
OUT_DIR = volatility.ROOT / "portfolio_results"

RULES = ("topk", "invvar")
COSTS_BPS = (0, 5, 10, 20)
VAR_FLOOR = 1e-8       # annualized variance; typical values are ~0.04 (20% vol)
DAYS = 252


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_returns(data_path=DATA_PATH):
    return pd.read_parquet(data_path, columns=["date", "permno", "ret"])


def load_test(pred_path, scaler_path, returns, floor=VAR_FLOOR):
    """Test rows as (date, permno, pv, c, ret): predicted and realized annualized variance,
    floored at `floor`, and the day's return. Sorted by (date, permno). Also returns the
    number of rows floored, for pred and for c."""
    df = pd.read_parquet(pred_path, columns=["date", "permno", "split", "y", "pred"])
    df = df[df["split"] == "test"].drop(columns="split")
    sc = json.loads(Path(scaler_path).read_text())["y_scaler"]["test"]
    pv = baselines.to_variance(df["pred"].to_numpy(), sc["mean"], sc["std"])
    c = baselines.to_variance(df["y"].to_numpy(), sc["mean"], sc["std"])
    floored = {"pred": int((pv < floor).sum()), "realized": int((c < floor).sum())}
    df = df.assign(pv=np.maximum(pv, floor), c=np.maximum(c, floor))[["date", "permno", "pv", "c"]]

    df = df.merge(returns, on=["date", "permno"], how="left", validate="one_to_one")
    if df["ret"].isna().any():
        raise ValueError(f"{df['ret'].isna().sum()} test rows have no return in the cleaned data")
    return df.sort_values(["date", "permno"], ignore_index=True), floored


# ---------------------------------------------------------------------------
# Rules (one day: arrays over that day's stocks)
# ---------------------------------------------------------------------------

def k_for(n, k=None):
    """Fixed k, or round(n / 5) with halves rounded up."""
    return int(k) if k is not None else max(1, int(np.floor(n / 5 + 0.5)))


def lowest(values, permno, k):
    """Indices of the k smallest values, ties broken by lowest permno."""
    return np.lexsort((permno, values))[:k]


def weights(pv, permno, rule, k):
    n = len(pv)
    if rule == "topk":
        w = np.zeros(n)
        w[lowest(pv, permno, k)] = 1.0 / k
        return w
    if rule == "invvar":
        inv = 1.0 / pv
        return inv / inv.sum()
    if rule == "equal":
        return np.full(n, 1.0 / n)
    raise ValueError(f"unknown rule {rule!r}")


def regret(w, c, permno, rule, k):
    """Regret of holding w on a day with realized variances c, under `rule`'s formula."""
    if rule == "topk":
        return float(w @ c - c[lowest(c, permno, k)].mean())   # w @ c = mean c of the holdings
    if rule == "invvar":
        return float((w ** 2) @ c - 1.0 / (1.0 / c).sum())
    raise ValueError(f"unknown rule {rule!r}")


# ---------------------------------------------------------------------------
# Daily series and summary
# ---------------------------------------------------------------------------

def daily_series(frame, rule, k=None, hold=None):
    """One row per test day: date, ret (portfolio), turnover, regret, ew_regret, n.

    hold: which weights to hold; defaults to `rule`, or "equal" for the equal-weight
    reference. Regret always uses `rule`'s formula."""
    hold = hold or rule
    rows, prev = [], None   # prev: yesterday's weights drifted by yesterday's returns
    for date, d in frame.groupby("date", sort=True):
        permno, pv, c, ret = (d[col].to_numpy() for col in ("permno", "pv", "c", "ret"))
        n, kk = len(d), k_for(len(d), k)
        w = weights(pv, permno, hold, kk)
        w_now = pd.Series(w, index=permno)
        turnover = np.nan if prev is None else 0.5 * w_now.sub(prev, fill_value=0.0).abs().sum()
        drifted = w_now * (1.0 + ret)
        prev = drifted / drifted.sum()
        rows.append({"date": date, "ret": float(w @ ret), "turnover": turnover,
                     "regret": regret(w, c, permno, rule, kk),
                     "ew_regret": regret(weights(pv, permno, "equal", kk), c, permno, rule, kk), "n": n})
    return pd.DataFrame(rows)


def sharpe(r):
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else np.nan


def summarize(daily, costs_bps=COSTS_BPS):
    r = daily["ret"]
    wealth = (1.0 + r).cumprod()
    out = {
        "mean_regret": float(daily["regret"].mean()),
        "normalized_regret": float(daily["regret"].mean() / daily["ew_regret"].mean()),
        "mean_daily_return": float(r.mean()),
        "ann_return": float(r.mean() * DAYS),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(DAYS)),
        "sharpe": sharpe(r),
    }
    turnover = daily["turnover"].fillna(0.0)          # first day: no turnover charged
    for bps in costs_bps:
        out[f"net_sharpe_{bps}bps"] = sharpe(r - bps / 1e4 * turnover)
    out["max_drawdown"] = float((wealth / wealth.cummax() - 1.0).min())
    out["mean_turnover"] = float(daily["turnover"].mean())   # skips the first day
    return out


def evaluate(pred_path, scaler_path, rule, k=None, returns=None, costs_bps=COSTS_BPS, floor=VAR_FLOOR):
    """Metrics dict for one prediction file under one rule ("topk" or "invvar")."""
    returns = load_returns() if returns is None else returns
    frame, _ = load_test(pred_path, scaler_path, returns, floor)
    return summarize(daily_series(frame, rule, k), costs_bps)


# ---------------------------------------------------------------------------
# Run over all prediction files
# ---------------------------------------------------------------------------

def git_commit():
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=volatility.ROOT, capture_output=True,
                                        text=True, check=True).stdout.strip()
        return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain", "--", "src") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run(pred_dir=PRED_DIR, scaler_dir=SCALER_DIR, data_path=DATA_PATH, out_dir=OUT_DIR, k=None,
        costs_bps=COSTS_BPS, floor=VAR_FLOOR):
    out_dir = Path(out_dir)
    (out_dir / "daily").mkdir(parents=True, exist_ok=True)
    returns = load_returns(data_path)

    frames, floored = {}, {}
    for path in sorted(Path(pred_dir).glob("*.parquet")):
        scaler = Path(scaler_dir) / f"{path.stem}.json"
        if not scaler.exists():
            print(f"skipping {path.name}: no scaler file {scaler}")
            continue
        name = path.stem.removeprefix("baseline_")
        frames[name], floored[name] = load_test(path, scaler, returns, floor)
    if not frames:
        raise FileNotFoundError(f"no prediction files with scalers in {pred_dir}")

    rows = []
    def add(name, rule, daily):
        daily[["date", "ret", "turnover", "regret"]].to_parquet(out_dir / "daily" / f"{name}_{rule}.parquet", index=False)
        rows.append({"method": name, "rule": rule, **summarize(daily, costs_bps)})
        return daily

    for name, frame in frames.items():
        for rule in RULES:
            daily = add(name, rule, daily_series(frame, rule, k))
            assert (daily["regret"] > -1e-12).all(), (name, rule, daily["regret"].min())
            if name == "oracle":
                assert daily["regret"].abs().max() < 1e-10, (rule, daily["regret"].abs().max())

    # equal weight over all stocks: the normalization reference (same universe as the files)
    ref = frames.get("oracle", next(iter(frames.values())))
    for rule in RULES:
        add("equal_weight", rule, daily_series(ref, rule, k, hold="equal"))

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "baseline_portfolio_metrics.csv", index=False)

    per_day = ref.groupby("date").size()
    info = {
        "git_commit": git_commit(),
        "run_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "k_rule": f"fixed k = {k}" if k is not None else "k = round(n_t / 5), halves rounded up",
        "costs_bps": list(costs_bps),
        "variance_floor": floor,
        "rows_at_floor": floored,
        "test_days": int(len(per_day)),
        "test_period": [str(per_day.index.min().date()), str(per_day.index.max().date())],
        "stocks_per_day": {"min": int(per_day.min()), "median": float(per_day.median()), "max": int(per_day.max())},
        "timing": "weights formed at the close of day t-1 from data through t-1; earn ret on day t",
        "sharpe": "no risk-free rate",
        "prediction_files": sorted(frames),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=1))
    return table, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None, help="fixed k for topk (default round(n/5))")
    ap.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    ap.add_argument("--scaler-dir", type=Path, default=SCALER_DIR)
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    table, info = run(args.pred_dir, args.scaler_dir, args.data, args.out, args.k)
    spd = info["stocks_per_day"]
    print(f"test period {info['test_period'][0]} to {info['test_period'][1]}: {info['test_days']} days, "
          f"stocks per day min {spd['min']} / median {spd['median']:g} / max {spd['max']}")
    print(f"{info['k_rule']}; variance floor {info['variance_floor']:g}, rows at floor {info['rows_at_floor']}")
    print("timing: weights formed at the close of day t-1, earn ret on day t")
    print("Sharpe and net Sharpe use no risk-free rate; net Sharpe charges bps per unit of turnover; "
          "regret in annualized variance units\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(table.to_string(index=False))
    print(f"\nwrote {args.out / 'baseline_portfolio_metrics.csv'}, run_info.json and daily/")


if __name__ == "__main__":
    main()
