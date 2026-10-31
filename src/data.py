"""Fama-French data reader.

Reads the two raw French Data Library CSVs in data/raw/ (see data/raw/SOURCES.md):
  - F-F_Research_Data_Factors.csv : monthly Mkt-RF, SMB, HML, RF
  - 25_Portfolios_5x5.csv         : monthly value-weighted returns of the 25 size/BM portfolios

All returned values are monthly simple returns in decimals (the files store percent),
indexed by a monthly pandas PeriodIndex.
"""

from pathlib import Path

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
