import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import baselines_walkforward as bl  # noqa: E402


def correlated_X(n=5000, p=100, seed=0):
    """Lags of an AR(1) series: strongly correlated columns, like the real features."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + p)
    s = np.zeros_like(z)
    for i in range(1, len(z)):
        s[i] = 0.8 * s[i - 1] + z[i]
    X = np.lib.stride_tricks.sliding_window_view(s, p)[:n]
    y = 0.3 + X[:, -5:] @ np.array([0.1, 0.1, 0.2, 0.2, 0.3]) + rng.standard_normal(n)
    return X.copy(), y


def test_ewma_weights():
    w = bl.ewma_weights(100)
    assert np.isclose(w.sum(), 1)
    assert w.argmax() == 99                       # feature_99 is the most recent day
    assert np.all(np.diff(w) > 0)
    np.testing.assert_allclose(w[:-1] / w[1:], 0.94)


def test_har_features_on_hand_made_window():
    v = np.ones(100)
    v[-1] = 4.0                                   # feature_99 (most recent day) has variance 4
    # log of the average variance: last 1 -> 4, last 5 -> (4 + 4) / 5, last 22 -> (4 + 21) / 22
    np.testing.assert_allclose(bl.har_features(np.log(v)[None, :]), [[np.log(4), np.log(1.6), np.log(25 / 22)]])


def test_ols_lstsq_matches_normal_equations():
    X, y = correlated_X()
    a = bl.ols_lstsq(X, y)
    b = bl.ols_normal(X, y, chunk=777)            # several uneven chunks
    assert np.abs(a - b).max() < 1e-8


def test_ridge_limits():
    X, y = correlated_X()
    G, b = bl.gram(X, y)
    np.testing.assert_allclose(bl.ridge_from_gram(G, b, 1e-10), bl.ols_lstsq(X, y), atol=1e-8)
    # huge lambda: slopes shrink to 0, intercept (unpenalized) -> mean(y)
    big = bl.ridge_from_gram(G, b, 1e12)
    assert np.abs(big[1:]).max() < 1e-6 and np.isclose(big[0], y.mean(), atol=1e-6)


def test_metrics():
    y = np.array([3.0, 1.0, 2.0, 5.0, 4.0, 6.0])
    date = np.array([1, 1, 1, 2, 2, 2])
    assert bl.nmse(y, y) == 0 and bl.daily_rank_corr(y, y, date) == 1
    assert np.isclose(bl.nmse(np.full_like(y, y.mean()), y), 1)  # predicting the mean
    # date 1 order reversed (-1), date 2 order kept (+1)
    pred = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
    assert np.isclose(bl.daily_rank_corr(pred, y, date), 0.0)


def test_scaling_round_trip():
    v = np.array([0.01, 0.04, 0.25])
    log_v, mean, std = np.log(v), -3.2, 1.1
    z = (log_v - mean) / std
    np.testing.assert_allclose(bl.to_variance(z, mean, std), v)


def synthetic_panel(path, T=400, n=12, seed=0):
    """Long panel like sp500_daily_clean.parquet: AR(1) log variance per stock."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=T)
    rows = []
    for p in range(n):
        lv = np.zeros(T)
        lv[0] = -3
        for t in range(1, T):
            lv[t] = -3 + 0.9 * (lv[t - 1] + 3) + 0.4 * rng.standard_normal()
        rows += [(10000 + p, dates[t], t, float(np.exp(lv[t]))) for t in range(T) if (p, t) != (3, 250)]
    df = pd.DataFrame(rows, columns=["permno", "date", "t", "var"])
    df.to_parquet(path, index=False)
    return df


def test_end_to_end_on_synthetic_panel(tmp_path):
    panel = synthetic_panel(tmp_path / "clean.parquet")
    lags = 25
    settings = dict(target_col="var", lookback=0, step=80, ratio_train=3, ratio_val=1, ratio_test=1,
                    lags=lags, scale=True, annualize=True, scale_type="logstandard", clip=0.1)
    res = tmp_path / "results"
    table = bl.run(tmp_path / "clean.parquet", tmp_path / "pred", settings, results_dir=res)

    assert set(table.index) == set(bl.METHODS)
    assert table.loc["oracle", "test_nmse"] == 0
    assert table.loc["ols", "test_nmse"] < 1 and table.loc["har", "test_nmse"] < 1   # real signal
    lam = table.loc["ridge", "lambda"]
    assert lam in bl.RIDGE_LAMBDAS

    wide = panel.pivot(index="t", columns="permno", values="var")
    for name in bl.METHODS:
        df = pd.read_parquet(tmp_path / "pred" / f"baseline_{name}.parquet")
        assert list(df.columns) == bl.COLUMNS
        assert set(df["split"]) == {"val", "test"} and (df["method"] == name).all()
        assert not df[["date", "permno", "t", "y", "pred"]].isna().any().any()
        meta = json.loads((res / f"baseline_{name}.json").read_text())

        # ids line up: y is the standardized log variance of that stock on that day
        for s in ("val", "test"):
            d = df[df["split"] == s]
            m, sd = meta["y_scaler"][s]["mean"], meta["y_scaler"][s]["std"]
            raw = wide.to_numpy()[wide.index.get_indexer(d["t"]), wide.columns.get_indexer(d["permno"])]
            np.testing.assert_allclose(bl.to_variance(d["y"], m, sd), raw, rtol=1e-9)
            assert (d["date"].to_numpy() == pd.bdate_range("2000-01-03", periods=400)[d["t"]]).all()

            window = {"rolling_mean": lags, "mean_22": 22, "persistence": 1}.get(name)
            if window:
                # mean of the log variance over the `window` days before t, mapped into y space
                logv = np.log(wide.to_numpy())
                ti, pi = wide.index.get_indexer(d["t"]), wide.columns.get_indexer(d["permno"])
                expected = np.array([logv[t - window:t, p].mean() for t, p in zip(ti, pi)])
                np.testing.assert_allclose(d["pred"], (expected - m) / sd, rtol=1e-9, atol=1e-9)

            if name == "har":
                # the train fit's coefficients on log average variance over 1, 5, 22 days
                # reproduce val and test (no refit by default)
                c = pd.read_csv(res / "baseline_coefficients.csv").query("method == 'har'").set_index("term")["coef"]
                v = wide.to_numpy()
                ti, pi = wide.index.get_indexer(d["t"]), wide.columns.get_indexer(d["permno"])
                feats = {w: np.array([np.log(v[t - w:t, p].mean()) for t, p in zip(ti, pi)]) for w in (1, 5, 22)}
                log_pred = c["intercept"] + c["daily"] * feats[1] + c["weekly"] * feats[5] + c["monthly"] * feats[22]
                np.testing.assert_allclose(d["pred"], (log_pred - m) / sd, rtol=1e-9, atol=1e-9)

        # grid protocol: test is standardized with the train scalers and predicted from the train fit
        assert meta["y_scaler"]["test"] == meta["y_scaler"]["val"] and meta["test_predicted_from"] == "train fit"

    # summaries only in the committed folder: no per-stock rows there
    assert sorted(f.suffix for f in res.iterdir()) == [".csv", ".csv"] + [".json"] * len(bl.METHODS)
    pd.testing.assert_frame_equal(pd.read_csv(res / "baseline_metrics.csv", index_col="method"), table,
                                  check_dtype=False)
    coefs = pd.read_csv(res / "baseline_coefficients.csv")
    assert set(coefs["method"]) == {"ols", "har"} and set(coefs["fit_on"]) == {"train"}
    assert len(coefs[(coefs["method"] == "ols") & (coefs["fit_on"] == "train")]) == lags + 1

    # paper protocol: refit on train+val, test in the train+val scalers
    res2 = tmp_path / "results_refit"
    refit = bl.run(tmp_path / "clean.parquet", tmp_path / "pred_refit", settings, results_dir=res2, refit=True)
    assert set(pd.read_csv(res2 / "baseline_coefficients.csv")["fit_on"]) == {"train", "train_val"}
    meta = json.loads((res2 / "baseline_ols.json").read_text())
    assert meta["y_scaler"]["test"]["fit_on"] == "train_val" and meta["test_predicted_from"] == "train+val refit"
    assert refit.loc["ols", "val_nmse"] == table.loc["ols", "val_nmse"]          # val uses the train fit either way
    assert refit.loc["ols", "test_nmse"] != table.loc["ols", "test_nmse"]
