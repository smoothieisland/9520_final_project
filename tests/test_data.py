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


def test_calibration_window_and_shapes():
    cal = data.calibrate()
    assert (cal["start"], cal["end"], cal["n_months"]) == ("1963-07", "1994-12", 378)
    assert cal["B"].shape == (25, 3)
    assert cal["Sigma_f"].shape == (3, 3)
    assert cal["Sigma_eps"].shape == (25, 25)


def test_calibration_uses_no_data_after_cutoff():
    # Corrupting every month after 1994-12 must leave the calibration unchanged.
    base = data.calibrate()
    orig_f, orig_p = data.load_factors, data.load_portfolios
    cutoff = pd.Period("1994-12", freq="M")

    def corrupt(df):
        df = df.copy()
        df.loc[df.index > cutoff] = 9.99
        return df

    try:
        data.load_factors = lambda *a, **k: corrupt(orig_f(*a, **k))
        data.load_portfolios = lambda *a, **k: corrupt(orig_p(*a, **k))
        corrupted = data.calibrate()
    finally:
        data.load_factors, data.load_portfolios = orig_f, orig_p
    for k in ("B", "Sigma_f", "Sigma_eps", "Sigma"):
        np.testing.assert_array_equal(corrupted[k], base[k])
    assert corrupted["m"] == base["m"]


def test_sigma_equals_sample_covariance_of_excess_returns():
    cal = data.calibrate()
    R = data.load_fama_french(start="1963-07", end="1994-12")["excess"].to_numpy()
    np.testing.assert_allclose(cal["Sigma"], np.cov(R, rowvar=False), rtol=1e-10, atol=1e-14)


def test_covariances_are_positive_definite():
    cal = data.calibrate()
    for key in ("Sigma_f", "Sigma_eps", "Sigma"):
        assert np.linalg.eigvalsh(cal[key]).min() > 0, key


def test_sigma_is_spread_beyond_equal_weight_portfolio():
    cal = data.calibrate()
    S, n = cal["Sigma"], cal["Sigma"].shape[0]
    avg_var = np.trace(S) / n
    ew_var = S.sum() / n**2
    np.testing.assert_allclose(cal["sigma"] ** 2, avg_var - ew_var)


def test_calibration_round_trip():
    import tempfile

    cal = data.calibrate()
    with tempfile.TemporaryDirectory() as d:
        p = data.save_calibration(cal, Path(d) / "cal.json")
        back = data.load_calibration(p)
    for k in ("B", "Sigma_f", "Sigma_eps", "Sigma"):
        np.testing.assert_array_equal(back[k], cal[k])
    assert back["m"] == cal["m"] and back["sigma"] == cal["sigma"]
