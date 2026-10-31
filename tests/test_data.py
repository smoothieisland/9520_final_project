import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402


def test_factors_shape_and_first_row():
    f = data.load_factors()
    assert list(f.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert f.index[0] == pd.Period("1926-07", freq="M")
    assert len(f) == 1202  # 1926-07 .. 2026-08 in the 202608 vintage
    np.testing.assert_allclose(f.iloc[0].values, [0.0289, -0.0242, -0.0275, 0.0022])


def test_portfolios_shape_and_first_row():
    p = data.load_portfolios()
    assert p.shape == (1202, 25)
    assert p.columns[0] == "SMALL LoBM" and p.columns[-1] == "BIG HiBM"
    np.testing.assert_allclose(p.iloc[0, :3].values, [0.037806, -0.004119, -0.019223])
    assert not p.isna().any().any()


def test_monthly_tables_exclude_annual_rows():
    # Annual tables use 4-digit years; reading must stop before them.
    for df in (data.load_factors(), data.load_portfolios()):
        assert df.index.is_monotonic_increasing
        assert (df.index.to_timestamp().diff()[1:] < pd.Timedelta(days=32)).all()


def test_load_window_and_excess_returns():
    d = data.load_fama_french(start="1963-07", end="1994-12")
    assert len(d["excess"]) == 378
    assert d["excess"].index[0] == pd.Period("1963-07", freq="M")
    assert d["excess"].index[-1] == pd.Period("1994-12", freq="M")
    raw = data.load_portfolios().loc[d["excess"].index]
    np.testing.assert_allclose(d["excess"].values, raw.values - d["rf"].values[:, None])
    assert list(d["factors"].columns) == ["Mkt-RF", "SMB", "HML"]


def test_vintage():
    assert data.crsp_vintage(data.FF3_PATH) == "202608"
    assert data.crsp_vintage(data.FF25_PATH) == "202608"
