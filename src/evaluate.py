"""Portfolio evaluation of volatility predictions, matching the partner's grid definitions.

    python src/evaluate.py            # every *.parquet in data/processed/predictions/

Inputs: per-row prediction files (columns of baselines_walkforward.COLUMNS) and, for each, a scaler
JSON with the same name in volatility_predictions/. Each split is converted with its own
y scaler (y_scaler.val, y_scaler.test): annualized log variance = z * std + mean, so
  realized volatility c     = exp(y_log / 2)
  forecast variance   v_hat = exp(yhat_log)       (uncalibrated forecasts)

Timing. A row's date is its target day t: y is the Garman-Klass variance from day t's
open/high/low/close and the features are days t-100 .. t-1 (normalization_and_splits.py).
The portfolio is formed at the close of day t-1 and earns CRSP ret on day t. The universe
on day t ("eligible stocks") is the stocks with a test row that day.

Forecast metrics (standardized log variance):
  raw NMSE        = MSE(pred, y) / Var(y) on test
  calibrated NMSE = 1 - R^2 on test of a + b * pred, with a, b from OLS of y on pred on val,
                    in log variance (val and test can have different standardizations)
  rank            = mean daily cross-sectional Spearman correlation of pred and y on test

Rules, each test day, with regret in volatility units:
  topk   : weight 1/k on the k (= 100) lowest forecasts, ties to the lowest permno.
           regret = mean c of the held stocks - mean c of the k lowest c.
  invvar : (ours, not in the grid) w_i proportional to 1 / v_hat_i over all stocks.
           regret = sqrt(sum w^2 c^2) - sqrt(sum w*^2 c^2), w* proportional to 1 / c^2.
Normalized regret = mean_t regret / mean_t regret of equal weight on all eligible stocks
(same formula), so hindsight = 0 and equal weight = 1.

Turnover_t = 0.5 sum |w_t - w_{t-}|, w_{t-} = the previous day's weights drifted by that
day's returns and renormalized; stocks leaving the universe count as sold. The first test
day is left out of the mean, but building it from cash (turnover 0.5) is charged, as in
the grid's backtest. Costs: turnover_t x bps on day t's return. Vol % = annualized std of
gross returns x 100; annual cost % = mean turnover x 10 bps x 252 x 100; Sharpe =
annualized mean / annualized std, no risk-free rate; net Sharpe = annualized mean net
return / the gross annualized std (the grid's definition).

Writes to portfolio_results/:
  baseline_portfolio_metrics.csv   the summary table (aggregate only; committed)
  run_info.json                    settings, test range and rows, acceptance check
  daily/<method>_<rule>.parquet    date, ret, turnover, regret (git-ignored)
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import baselines_walkforward
import volatility

PRED_DIR = baselines_walkforward.PRED_DIR
SCALER_DIR = baselines_walkforward.RESULTS_DIR
DATA_PATH = baselines_walkforward.DATA_PATH
OUT_DIR = volatility.ROOT / "portfolio_results"

K = 100
RULES = ("topk", "invvar")
COST_BPS = 10           # main cost level
EXTRA_COST_BPS = 20     # extra column
DAYS = 252
NAMES = {"oracle": "hindsight"}   # file name -> method name in the table

COLUMNS = ["method", "rule", "raw_nmse", "calibrated_nmse", "calib_a", "calib_b", "rank_corr",
           "normalized_regret", "turnover", "ann_vol_pct", "annual_cost_pct", "sharpe",
           "net_sharpe_10bps", "net_sharpe_20bps"]

# Partner's grid (her table), for the acceptance check. Values as she reported them, so
# the number of decimals sets the rounding tolerance.
# tab:loss rows (NMSE there is calibrated) and the raw NMSE from her text. Her "Trailing" is
# the most recent day's log variance, i.e. our persistence.
_ROW = ("calibrated_nmse", "rank_corr", "normalized_regret", "turnover", "ann_vol_pct", "annual_cost_pct",
        "sharpe", "net_sharpe_10bps")
GRID = {
    "ols": {"raw_nmse": "0.5758", **dict(zip(_ROW, ("0.575", "0.601", "0.379", "0.215", "12.58", "5.43", "1.14", "0.70")))},
    "har": {"raw_nmse": "0.5923", **dict(zip(_ROW, ("0.595", "0.587", "0.391", "0.257", "12.61", "6.48", "1.15", "0.64")))},
    "trailing": dict(zip(_ROW, ("0.722", "0.465", "0.500", "0.611", "13.47", "15.39", "1.10", "-0.05"))),
}
FIRST_DAY_TURNOVER = 0.5   # building the first portfolio from cash: 0.5 * sum |w - 0|


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_returns(data_path=DATA_PATH):
    return pd.read_parquet(data_path, columns=["date", "permno", "ret"])


def load_predictions(pred_path, scaler_path, returns):
    """(val, test) rows of a prediction file, each with pred_log and y_log (annualized log
    variance, from that split's y scaler). Test rows also get v_hat (forecast variance),
    c (realized volatility) and ret, and are sorted by (date, permno)."""
    df = pd.read_parquet(pred_path, columns=["date", "permno", "split", "y", "pred"])
    scalers = json.loads(Path(scaler_path).read_text())["y_scaler"]

    def with_logs(split):
        sc = scalers[split]
        d = df[df["split"] == split].drop(columns="split")
        return d.assign(pred_log=d["pred"] * sc["std"] + sc["mean"], y_log=d["y"] * sc["std"] + sc["mean"])

    val, test = with_logs("val"), with_logs("test")
    test = test.assign(v_hat=np.exp(test["pred_log"]), c=np.exp(test["y_log"] / 2))

    test = test.merge(returns, on=["date", "permno"], how="left", validate="one_to_one")
    if test["ret"].isna().any():
        raise ValueError(f"{test['ret'].isna().sum()} test rows have no return in the cleaned data")
    return val, test.sort_values(["date", "permno"], ignore_index=True)


# ---------------------------------------------------------------------------
# Forecast metrics
# ---------------------------------------------------------------------------

def calibration(pred, y):
    """(a, b) of the OLS fit y = a + b * pred."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    b = np.cov(pred, y, ddof=0)[0, 1] / np.var(pred)
    return float(y.mean() - b * pred.mean()), float(b)


def forecast_metrics(val, test):
    """Raw NMSE (the same in standardized and log space within a split), calibrated NMSE with
    a, b fit on val in log variance, and rank correlation, all on test."""
    a, b = calibration(val["pred_log"], val["y_log"])
    return {"raw_nmse": baselines_walkforward.nmse(test["pred"].to_numpy(), test["y"].to_numpy()),
            "calibrated_nmse": baselines_walkforward.nmse(a + b * test["pred_log"].to_numpy(), test["y_log"].to_numpy()),
            "calib_a": a, "calib_b": b,
            "rank_corr": baselines_walkforward.daily_rank_corr(test["pred"].to_numpy(), test["y"].to_numpy(), test["date"])}


# ---------------------------------------------------------------------------
# Rules (one day: arrays over that day's stocks)
# ---------------------------------------------------------------------------

def lowest(values, permno, k):
    """Indices of the k smallest values, ties broken by lowest permno."""
    return np.lexsort((permno, values))[:k]


def weights(v_hat, permno, rule, k=K):
    n = len(v_hat)
    if rule == "topk":
        w = np.zeros(n)
        w[lowest(v_hat, permno, k)] = 1.0 / min(k, n)
        return w
    if rule == "invvar":
        inv = 1.0 / v_hat
        return inv / inv.sum()
    if rule == "equal":
        return np.full(n, 1.0 / n)
    raise ValueError(f"unknown rule {rule!r}")


def regret(w, c, permno, rule, k=K):
    """Regret of holding w on a day with realized volatilities c, in volatility units."""
    if rule == "topk":
        return float(w @ c - c[lowest(c, permno, k)].mean())    # w @ c = mean c of the holdings
    if rule == "invvar":
        best = 1.0 / np.sqrt((1.0 / c ** 2).sum())               # w* proportional to 1 / c^2
        return float(np.sqrt((w ** 2) @ (c ** 2)) - best)
    raise ValueError(f"unknown rule {rule!r}")


# ---------------------------------------------------------------------------
# Daily series and summary
# ---------------------------------------------------------------------------

def daily_series(frame, rule, k=K, hold=None):
    """One row per test day: date, ret (portfolio), turnover, regret, ew_regret, n.
    frame needs date, permno, v_hat, c, ret. hold: which weights to hold (default `rule`;
    "equal" for the equal-weight reference); regret always uses `rule`'s formula."""
    hold = hold or rule
    rows, prev = [], None   # prev: yesterday's weights drifted by yesterday's returns
    for date, d in frame.groupby("date", sort=True):
        permno, v_hat, c, ret = (d[col].to_numpy() for col in ("permno", "v_hat", "c", "ret"))
        w = weights(v_hat, permno, hold, k)
        w_now = pd.Series(w, index=permno)
        turnover = np.nan if prev is None else 0.5 * w_now.sub(prev, fill_value=0.0).abs().sum()
        drifted = w_now * (1.0 + ret)
        prev = drifted / drifted.sum()
        rows.append({"date": date, "ret": float(w @ ret), "turnover": turnover,
                     "regret": regret(w, c, permno, rule, k),
                     "ew_regret": regret(weights(v_hat, permno, "equal"), c, permno, rule, k), "n": len(d)})
    return pd.DataFrame(rows)


def sharpe(r):
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else np.nan


def net_sharpe(r, cost):
    """Annualized mean of r - cost over the annualized std of r (gross), as in the grid."""
    sd = r.std(ddof=1)
    return float((r - cost).mean() / sd * np.sqrt(DAYS)) if sd > 0 else np.nan


def summarize(daily):
    r = daily["ret"]
    turnover = daily["turnover"].fillna(FIRST_DAY_TURNOVER)  # first day: building from cash
    return {
        "normalized_regret": float(daily["regret"].mean() / daily["ew_regret"].mean()),
        "mean_regret": float(daily["regret"].mean()),
        "turnover": float(daily["turnover"].mean()),          # skips the first day
        "ann_vol_pct": float(r.std(ddof=1) * np.sqrt(DAYS) * 100),
        "annual_cost_pct": float(daily["turnover"].mean() * COST_BPS / 1e4 * DAYS * 100),
        "sharpe": sharpe(r),
        "net_sharpe_10bps": net_sharpe(r, COST_BPS / 1e4 * turnover),
        "net_sharpe_20bps": net_sharpe(r, EXTRA_COST_BPS / 1e4 * turnover),
    }


def evaluate(pred_path, scaler_path, rule, k=K, returns=None):
    """Forecast and portfolio metrics for one prediction file under one rule."""
    returns = load_returns() if returns is None else returns
    val, test = load_predictions(pred_path, scaler_path, returns)
    return {**forecast_metrics(val, test), **summarize(daily_series(test, rule, k))}


# ---------------------------------------------------------------------------
# Acceptance check against the grid
# ---------------------------------------------------------------------------

def compare(row, grid_values):
    """[(metric, ours, hers, ok)], ok = equal after rounding ours to her decimals."""
    out = []
    for metric, hers in grid_values.items():
        ours = row.get(metric, np.nan)
        decimals = len(hers.split(".")[1]) if "." in hers else 0
        ok = bool(np.isfinite(ours)) and abs(ours - float(hers)) <= 0.5 * 10 ** -decimals + 1e-12
        out.append((metric, ours, float(hers), ok))
    return out


def acceptance(table):
    topk = table[table["rule"] == "topk"].set_index("method")
    lines, report = [], {}

    def block(title, ours_name, grid_name, required):
        if ours_name not in topk.index:
            lines.append(f"{title}: no '{ours_name}' predictions")
            return
        res = compare(topk.loc[ours_name].to_dict(), GRID[grid_name])
        report[f"{ours_name}_vs_{grid_name}"] = {m: {"ours": o, "grid": h, "match": ok} for m, o, h, ok in res}
        verdict = ("PASS" if all(ok for *_, ok in res) else "FAIL") if required else \
                  f"{sum(ok for *_, ok in res)}/{len(res)} match"
        lines.append(f"{title}: {verdict}")
        lines.extend(f"  {m:<18} ours {o:9.4f}   grid {h:9.4f}   {'ok' if ok else 'DIFFERS'}" for m, o, h, ok in res)

    block("OLS vs grid OLS", "ols", "ols", required=True)
    block("HAR vs grid HAR", "har", "har", required=True)
    block("persistence vs grid Trailing", "persistence", "trailing", required=True)
    for key in ("ols_vs_ols", "har_vs_har", "persistence_vs_trailing"):
        report[key.split("_vs_")[0] + "_pass"] = all(v["match"] for v in report.get(key, {"x": {"match": False}}).values())
    return lines, report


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


def run(pred_dir=PRED_DIR, scaler_dir=SCALER_DIR, data_path=DATA_PATH, out_dir=OUT_DIR, k=K):
    out_dir = Path(out_dir)
    (out_dir / "daily").mkdir(parents=True, exist_ok=True)
    returns = load_returns(data_path)

    files = {}
    for path in sorted(Path(pred_dir).glob("*.parquet")):
        scaler = Path(scaler_dir) / f"{path.stem}.json"
        if not scaler.exists():
            print(f"skipping {path.name}: no scaler file {scaler}")
            continue
        stem = path.stem.removeprefix("baseline_")
        files[NAMES.get(stem, stem)] = load_predictions(path, scaler, returns)
    if not files:
        raise FileNotFoundError(f"no prediction files with scalers in {pred_dir}")

    rows = []
    def add(name, rule, daily, forecast):
        daily[["date", "ret", "turnover", "regret"]].to_parquet(out_dir / "daily" / f"{name}_{rule}.parquet", index=False)
        rows.append({"method": name, "rule": rule, **forecast, **summarize(daily)})
        return daily

    for name, (val, test) in files.items():
        forecast = forecast_metrics(val, test)
        if forecast["calib_b"] <= 0:
            print(f"warning: {name} has calibration slope b = {forecast['calib_b']:.4f} <= 0")
        for rule in RULES:
            daily = add(name, rule, daily_series(test, rule, k), forecast)
            assert (daily["regret"] > -1e-12).all(), (name, rule, daily["regret"].min())
            if name == "hindsight":
                assert daily["regret"].abs().max() < 1e-10, (rule, daily["regret"].abs().max())

    # equal weight over all eligible stocks: the normalization reference
    ref = files.get("hindsight", next(iter(files.values())))[1]
    for rule in RULES:
        add("equal_weight", rule, daily_series(ref, rule, k, hold="equal"), {})

    table = pd.DataFrame(rows)
    table[COLUMNS].to_csv(out_dir / "baseline_portfolio_metrics.csv", index=False)
    check_lines, check = acceptance(table)

    per_day = ref.groupby("date").size()
    info = {
        "git_commit": git_commit(),
        "run_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "k": k,
        "regret_units": "annualized volatility, c = exp(y_log / 2) (topk: mean c; invvar: sqrt(sum w^2 c^2))",
        "costs_bps": {"main": COST_BPS, "extra": EXTRA_COST_BPS},
        "test_period": [str(per_day.index.min().date()), str(per_day.index.max().date())],
        "test_days": int(len(per_day)),
        "test_rows": int(len(ref)),
        "stocks_per_day": {"min": int(per_day.min()), "median": float(per_day.median()), "max": int(per_day.max())},
        "timing": "weights formed at the close of day t-1 from data through t-1; earn ret on day t",
        "sharpe": "no risk-free rate",
        "turnover": "first test day (from cash) excluded from the mean; its build (0.5) is charged",
        "net_sharpe": "annualized mean net return / annualized std of gross returns",
        "calibration": "a + b * pred fit on val in log variance (each split's own scaler)",
        "prediction_files": sorted(files),
        "acceptance_check": check,
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=1))
    return table, info, check_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    ap.add_argument("--scaler-dir", type=Path, default=SCALER_DIR)
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    table, info, check_lines = run(args.pred_dir, args.scaler_dir, args.data, args.out, args.k)
    spd = info["stocks_per_day"]
    print(f"test period {info['test_period'][0]} to {info['test_period'][1]}: {info['test_days']} days, "
          f"{info['test_rows']:,} rows, stocks per day min {spd['min']} / median {spd['median']:g} / max {spd['max']}")
    print(f"k = {info['k']}; regret in annualized volatility; costs {COST_BPS} bps (and {EXTRA_COST_BPS}) "
          f"per unit of turnover; Sharpe with no risk-free rate\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(table[COLUMNS].to_string(index=False, na_rep=""))
    print()
    print("\n".join(check_lines))
    print(f"\nwrote {args.out / 'baseline_portfolio_metrics.csv'}, run_info.json and daily/")


if __name__ == "__main__":
    main()
