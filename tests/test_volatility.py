import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import volatility  # noqa: E402


def frame(rows):
    """Small panel in the paper's (legacy) column names."""
    cols = ["permno", "date", "ret", "close", "vol", "open", "high", "low", "cfacpr"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_garman_klass_by_hand():
    # O=99, H=102, L=98, C=101: 0.5 ln(102/98)^2 - 0.3863 ln(101/99)^2 = 0.000646 per day
    df = frame([(1, "2020-01-02", 0.01, 101, 1e5, 99, 102, 98, 1.0)])
    var = volatility.compute_variance(df)["var"].iloc[0]
    expected = 0.5 * np.log(102 / 98) ** 2 - (2 * np.log(2) - 1) * np.log(101 / 99) ** 2
    assert abs(expected - 0.000646) < 1e-6
    np.testing.assert_allclose(var, 252 * expected, rtol=1e-12)
    assert volatility.compute_variance(df, annualize=False)["var"].iloc[0] == expected


def test_split_adjustment_leaves_variance_unchanged():
    df = frame([(1, "2020-01-02", 0.0, 101, 1e5, 99, 102, 98, 2.0)])
    adj = volatility.adjust_for_splits(df)
    np.testing.assert_allclose(adj[["close", "open", "high", "low"]].iloc[0], [50.5, 49.5, 51, 49])
    np.testing.assert_allclose(volatility.compute_variance(adj)["var"],
                               volatility.compute_variance(df)["var"], rtol=1e-12)


def test_fills_follow_paper_order_and_stay_within_stock():
    nan = np.nan
    df = frame([
        (1, "2020-01-02", 0.01, 100, 10, nan, 101, 99, 1.0),  # first row, no open -> same-day close
        (1, "2020-01-03", nan, nan, nan, nan, nan, nan, 1.0),  # all prices missing -> forward fill
        (1, "2020-01-06", 0.02, 103, 10, nan, 104, 101, 1.0),  # open -> previous close
        (2, "2020-01-02", 0.00, nan, 10, nan, 50, 48, 1.0),    # new stock: nothing carried over
    ])
    out = volatility.handle_nans(df).set_index(["permno", "date"])
    a = out.loc[1]
    assert a.loc["2020-01-02", "open"] == 100
    assert list(a.loc["2020-01-03", ["close", "high", "low", "open"]]) == [100, 101, 99, 100]
    assert a.loc["2020-01-03", "ret"] == 0 and a.loc["2020-01-03", "vol"] == 0
    assert a.loc["2020-01-06", "open"] == 100  # previous (filled) close
    b = out.loc[2].iloc[0]
    assert np.isnan(b["close"]) and b["open"] == 49  # no close anywhere -> high/low midpoint


def test_dropna_and_legacy_price_conventions():
    df = frame([
        (1, "2020-01-02", 0.0, 100, 10, 99, 101, 98, 1.0),
        (1, "2020-01-03", 0.0, 100, 10, 99, 101, 98, np.nan),  # missing cfacpr: dropped
        (1, "2020-01-06", 0.0, -100, 10, 99, 101, 98, 1.0),    # bid/ask midpoint: ln(-) = NaN, dropped
        (1, "2020-01-07", 0.0, 0, 10, 99, 101, 98, 1.0),       # no price: -inf, kept for clipping
    ])
    out = volatility.compute_variance(volatility.handle_nans(df))
    assert list(out["date"].dt.day) == [2, 7]
    assert np.isneginf(out["var"].iloc[1])


def test_time_index_and_matrix():
    df = frame([
        (1, "2020-01-02", 0.0, 100, 10, 99, 101, 98, 1.0),
        (1, "2020-01-06", 0.0, 100, 10, 99, 102, 98, 1.0),
        (2, "2020-01-03", 0.0, 50, 10, 49, 51, 48, 1.0),
    ])
    out = volatility.create_time_index(volatility.compute_variance(volatility.handle_nans(df)))
    assert out.sort_values("date")["t"].tolist() == [0, 1, 2]
    V = volatility.to_matrix(out)
    assert V.shape == (3, 2) and V.notna().sum().tolist() == [2, 1]
    assert V.index.is_monotonic_increasing
