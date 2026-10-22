"""Fama-French data reader.

Reads the two raw French Data Library CSVs in data/raw/ (see data/raw/SOURCES.md):
  - F-F_Research_Data_Factors.csv : monthly Mkt-RF, SMB, HML, RF
  - 25_Portfolios_5x5.csv         : monthly value-weighted returns of the 25 size/BM portfolios

All returned values are monthly simple returns in decimals (the files store percent),
indexed by a monthly pandas PeriodIndex.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
FF3_PATH = RAW_DIR / "ff3" / "F-F_Research_Data_Factors.csv"
FF25_PATH = RAW_DIR / "ff25" / "25_Portfolios_5x5.csv"

FACTOR_COLS = ["Mkt-RF", "SMB", "HML"]
FF25_TABLE = "Average Value Weighted Returns -- Monthly"
MISSING_CODES = (-99.99, -999.0)


def _read_table(path, title=None):
    """Read one monthly table from a French CSV.

    The files stack several tables, each a header row starting with ',' followed by
    data rows starting with a YYYYMM date. If `title` is given, the table is the one
    directly under the line with that title; otherwise it is the first table in the file.
    Reading stops at the first row that is not a 6-digit YYYYMM date, so annual tables
    (4-digit years) and later sections are never mixed in.
    """
    lines = Path(path).read_text().splitlines()

    if title is None:
        header_idx = next(i for i, line in enumerate(lines) if line.startswith(","))
    else:
        matches = [i for i, line in enumerate(lines) if line.strip() == title]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one table titled {title!r} in {path}, found {len(matches)}")
        header_idx = matches[0] + 1
        if not lines[header_idx].startswith(","):
            raise ValueError(f"no header row under {title!r} in {path}")

    columns = [c.strip() for c in lines[header_idx].split(",")[1:]]
    dates, rows = [], []
    for line in lines[header_idx + 1:]:
        fields = [f.strip() for f in line.split(",")]
        if not (len(fields[0]) == 6 and fields[0].isdigit()):
            break
        if len(fields) != len(columns) + 1:
            raise ValueError(f"row {fields[0]} in {path} has {len(fields) - 1} values, expected {len(columns)}")
        dates.append(fields[0])
        rows.append([float(f) for f in fields[1:]])

    index = pd.PeriodIndex(pd.to_datetime(dates, format="%Y%m"), freq="M", name="month")
    df = pd.DataFrame(rows, index=index, columns=columns)
    df = df.mask(df.isin(MISSING_CODES))
    return df / 100.0


def load_factors(path=FF3_PATH):
    """Monthly Mkt-RF, SMB, HML and RF, in decimals."""
    df = _read_table(path)
    expected = FACTOR_COLS + ["RF"]
    if list(df.columns) != expected:
        raise ValueError(f"unexpected factor columns {list(df.columns)}, expected {expected}")
    return df


def load_portfolios(path=FF25_PATH):
    """Monthly value-weighted raw returns of the 25 size/BM portfolios, in decimals."""
    df = _read_table(path, title=FF25_TABLE)
    if df.shape[1] != 25:
        raise ValueError(f"expected 25 portfolio columns, found {df.shape[1]}")
    return df


def load_fama_french(start="1963-07", end=None, ff3_path=FF3_PATH, ff25_path=FF25_PATH):
    """Aligned monthly data for [start, end] (inclusive, 'YYYY-MM'; end=None means latest).

    Returns a dict with
      excess  : 25 portfolio excess returns, R_i - RF            (T x 25 DataFrame)
      factors : Mkt-RF, SMB, HML (already excess / long-short)   (T x 3 DataFrame)
      rf      : 1-month T-bill rate                              (Series)
    Raises if any value in the requested window is missing.
    """
    factors = load_factors(ff3_path)
    portfolios = load_portfolios(ff25_path)

    months = factors.index.intersection(portfolios.index)
    months = months[months >= pd.Period(start, freq="M")]
    if end is not None:
        months = months[months <= pd.Period(end, freq="M")]
    if len(months) == 0:
        raise ValueError(f"no months in window {start} to {end}")
    expected = pd.period_range(months[0], months[-1], freq="M")
    if not months.equals(expected):
        raise ValueError("factor and portfolio files do not share a contiguous run of months in the window")

    factors = factors.loc[months]
    portfolios = portfolios.loc[months]
    if factors.isna().any().any() or portfolios.isna().any().any():
        raise ValueError(f"missing values in window {months[0]} to {months[-1]}")

    rf = factors["RF"]
    return {
        "excess": portfolios.sub(rf, axis=0),
        "factors": factors[FACTOR_COLS],
        "rf": rf,
    }


def crsp_vintage(path):
    """The 'created using the YYYYMM CRSP database' tag from a French CSV's first line."""
    first = Path(path).read_text().splitlines()[0]
    tag = [w for w in first.split() if len(w) == 6 and w.isdigit()]
    return tag[0] if tag else None


# ---------------------------------------------------------------------------
# Calibration of the synthetic noise model  r = mu + B f + eps
# ---------------------------------------------------------------------------

CALIBRATION_START = "1963-07"
CALIBRATION_END = "1994-12"  # last month before the first real-data test block
CALIBRATION_DIR = RAW_DIR.parent / "calibration"


def calibrate(start=CALIBRATION_START, end=CALIBRATION_END):
    """Estimate the noise model from FF25 excess returns over [start, end].

    For each portfolio i, OLS of R^e_{i,t} = a_i + b_i' F_t + e_{i,t}. Then
      m         = mean of R^e over all portfolios and months
      B         = stacked slopes b_i                            (25 x 3)
      Sigma_f   = sample covariance of F, divisor T-1           (3 x 3)
      Sigma_eps = sample covariance of residuals, divisor T-1   (25 x 25)
      Sigma     = B Sigma_f B' + Sigma_eps                      (25 x 25)
      sigma     = sqrt(tr(M Sigma) / n), M = I - 11'/n
    With a common divisor, Sigma equals the sample covariance of R^e exactly,
    because OLS residuals are orthogonal to F and to the constant in-sample.
    Intercepts a_i are returned for the record but not used by the generator.
    """
    d = load_fama_french(start=start, end=end)
    R = d["excess"].to_numpy()   # T x n
    F = d["factors"].to_numpy()  # T x 3
    T, n = R.shape

    X = np.column_stack([np.ones(T), F])          # T x 4
    coef, *_ = np.linalg.lstsq(X, R, rcond=None)  # 4 x n
    a, B = coef[0], coef[1:].T                    # (n,), (n x 3)
    E = R - X @ coef                              # residuals, T x n

    Sigma_f = np.cov(F, rowvar=False)
    Sigma_eps = np.cov(E, rowvar=False)
    Sigma = B @ Sigma_f @ B.T + Sigma_eps

    M = np.eye(n) - np.ones((n, n)) / n
    sigma = float(np.sqrt(np.trace(M @ Sigma) / n))

    r2 = 1.0 - E.var(axis=0, ddof=1) / R.var(axis=0, ddof=1)
    return {
        "start": str(d["excess"].index[0]),
        "end": str(d["excess"].index[-1]),
        "n_months": T,
        "portfolios": list(d["excess"].columns),
        "factors": FACTOR_COLS,
        "vintage": crsp_vintage(FF25_PATH),
        "m": float(R.mean()),
        "a": a,
        "B": B,
        "Sigma_f": Sigma_f,
        "Sigma_eps": Sigma_eps,
        "Sigma": Sigma,
        "sigma": sigma,
        "r2": r2,
    }


_ARRAY_KEYS = ("a", "B", "Sigma_f", "Sigma_eps", "Sigma", "r2")


def calibration_path(start=CALIBRATION_START, end=CALIBRATION_END):
    return CALIBRATION_DIR / f"ff25_{start.replace('-', '')}_{end.replace('-', '')}.json"


def save_calibration(cal, path=None):
    """Write a calibration to JSON (arrays as nested lists, full float precision)."""
    path = Path(path) if path is not None else calibration_path(cal["start"], cal["end"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: (np.asarray(v).tolist() if k in _ARRAY_KEYS else v) for k, v in cal.items()}
    path.write_text(json.dumps(out, indent=1))
    return path


def load_calibration(path=None):
    """Read a calibration written by save_calibration; arrays come back as numpy."""
    path = Path(path) if path is not None else calibration_path()
    cal = json.loads(Path(path).read_text())
    for k in _ARRAY_KEYS:
        cal[k] = np.array(cal[k])
    return cal


if __name__ == "__main__":
    cal = calibrate()
    print(f"wrote {save_calibration(cal)}")
