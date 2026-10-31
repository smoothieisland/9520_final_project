import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import normalization_and_splits as wf  # noqa: E402

LAGS, STEP = 5, 40   # T_train = 120, T_val = T_test = 40 days


def panel(seed=0, T=400, n=30):
    """Long panel (permno, t, var). Every third stock is a member for all T days with no
    gaps; the rest have partial membership and ~2% missing days."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        start, stop = (0, T) if p % 3 == 0 else sorted(rng.integers(0, T, 2))
        for t in range(start, stop):
            if p % 3 and rng.random() < 0.02:
                continue
            rows.append((10000 + p, t, float(np.exp(rng.normal(-3, 1)))))
    return pd.DataFrame(rows, columns=["permno", "t", "var"])


def gen(df=None, keep_id_col=False, **kw):
    cfg = wf.WFConfig(**{"target_col": "var", "lags": LAGS, "step": STEP, **kw})
    return wf.WFCVGenerator(cfg, df_long=panel() if df is None else df, keep_id_col=keep_id_col)


def folds(g):
    names = ("Xtr ytr Xv yv Xte yte Xtr_val ytr_val Xte_merged yte_merged id_tr id_v id_te "
             "w_tr w_v w_te X_scaler y_scaler X_scaler_merged y_scaler_merged").split()
    return [dict(zip(names, f)) for f in g.folds()]


def test_fold_layout_and_windows_inside_splits():
    g = gen()
    # folds start every 40 days while start + 120 + 40 + 40 <= 400: t0 = 0, 40, ..., 200
    assert g.folds_count == 6
    tr_s, tr_w, va_s, va_w, te_s, te_w, all_w = g.stamps_and_windows_array
    assert (tr_s[1], va_s[1], te_s[1]) == (slice(40, 160), slice(160, 200), slice(200, 240))
    for stamps, windows in ((tr_s, tr_w), (va_s, va_w), (te_s, te_w)):
        for sl, ws in zip(stamps, windows):
            assert len(ws) == sl.stop - sl.start - LAGS
            # the whole window, y included, lies inside its split: no look-ahead
            assert all(sl.start <= a and b < sl.stop and b - a == LAGS for a, b in ws)
    assert all_w == [(i, i + LAGS) for i in range(400 - LAGS)]


def test_master_rows_are_lagged_values_and_complete():
    df = panel()
    g = gen(df, keep_id_col=True)
    m = g.df_master
    wide = df.pivot(index="permno", columns="t", values="var")
    for _, row in m.sample(200, random_state=0).iterrows():
        a, b = row["window"]
        expected = wide.loc[row["permno"], a:b].to_numpy()   # t = a..b inclusive
        np.testing.assert_array_equal(row[[f"feature_{i}" for i in range(LAGS)] + ["y"]].to_numpy(float), expected)
    # one row per (window, stock) with all LAGS + 1 values present, and no others
    n_complete = sum(wide.loc[:, a:b].notna().all(axis=1).sum() for a, b in g.stamps_and_windows_array[6])
    assert len(m) == n_complete
    assert not m.drop(columns="window").isna().any().any()


def test_unscaled_fold_matches_master_rows():
    g = gen(keep_id_col=True)
    f = folds(g)[2]
    m = g.df_master
    tr = m[m["window"].isin(g.stamps_and_windows_array[1][2])]
    np.testing.assert_array_equal(f["Xtr"], tr[[f"feature_{i}" for i in range(LAGS)]].to_numpy())
    np.testing.assert_array_equal(f["ytr"], tr[["y"]].to_numpy())          # y stays 2-D unscaled
    np.testing.assert_array_equal(f["id_tr"], tr["permno"].to_numpy())
    np.testing.assert_array_equal(f["Xtr_val"], np.concatenate([f["Xtr"], f["Xv"]]))
    assert f["X_scaler"] is None and len(f["w_tr"]) == len(f["Xtr"])


def test_clip_uses_training_percentiles_for_every_split():
    clip = 2.0
    raw, clipped = folds(gen())[0], folds(gen(clip=clip))[0]
    lo = min(np.percentile(raw["Xtr"], clip), np.percentile(raw["ytr"], clip))
    hi = max(np.percentile(raw["Xtr"], 100 - clip), np.percentile(raw["ytr"], 100 - clip))
    for s in ("tr", "v", "te"):
        X, y = raw["X" + s], raw["y" + s]
        keep = ((X >= lo) & (X <= hi)).all(1) & ((y >= lo) & (y <= hi)).all(1)
        np.testing.assert_array_equal(clipped["X" + s], X[keep])
        np.testing.assert_array_equal(clipped["y" + s], y[keep])
        assert list(clipped["w_" + s]) == list(raw["w_" + s][keep])
    assert len(clipped["Xtr"]) < len(raw["Xtr"])


def test_logstandard_scaling_as_in_vol_mlp_yaml():
    raw = folds(gen(clip=0.1))[0]
    f = folds(gen(clip=0.1, scale=True, scale_type="logstandard", annualize=True))[0]
    # X: log, then standardized per column on train; y: log, standardized as one column, 1-D
    np.testing.assert_allclose(f["Xtr"].mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(f["Xtr"].std(0), 1, rtol=1e-12)
    np.testing.assert_allclose(f["X_scaler"].inverse_transform(f["Xte"]), np.log(raw["Xte"]), rtol=1e-10)
    assert f["ytr"].shape == (len(raw["ytr"]),)
    np.testing.assert_allclose(f["y_scaler"].inverse_transform(f["yv"][:, None]), np.log(raw["yv"]), rtol=1e-10)
    # merged: refit on train + val, test rescaled with that fit
    logXtv = np.log(np.concatenate([raw["Xtr"], raw["Xv"]]))
    np.testing.assert_allclose(f["Xtr_val"], (logXtv - logXtv.mean(0)) / logXtv.std(0), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(f["X_scaler_merged"].inverse_transform(f["Xte_merged"]), np.log(raw["Xte"]), rtol=1e-10)


def test_standard_scaling_fits_train_and_train_val_separately():
    # Inputs are not scaled in place (theirs did so under pandas < 3): test is scaled with
    # the train fit, and the merged test with the train + val fit.
    raw = folds(gen())[0]
    f = folds(gen(scale=True, scale_type="standard"))[0]
    Xtr, Xtv = raw["Xtr"], np.concatenate([raw["Xtr"], raw["Xv"]])
    np.testing.assert_allclose(f["Xte"], (raw["Xte"] - Xtr.mean(0)) / Xtr.std(0), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(f["Xte_merged"], (raw["Xte"] - Xtv.mean(0)) / Xtv.std(0), rtol=1e-10, atol=1e-12)
    ytv = np.concatenate([raw["ytr"], raw["yv"]]).ravel()
    np.testing.assert_allclose(f["yte_merged"], (raw["yte"].ravel() - ytv.mean()) / ytv.std(), rtol=1e-10, atol=1e-12)

    # same result whether or not the input arrays are writable
    X = [raw[k].copy() for k in ("Xtr", "ytr", "Xv", "yv", "Xte", "yte")]
    frozen = [a.copy() for a in X]
    for a in frozen:
        a.flags.writeable = False
    for a, b in zip(wf.scale_split(*X, merge=True)[:10], wf.scale_split(*frozen, merge=True)[:10]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(X[4], raw["Xte"])   # input left unchanged


def test_noise_stacks_one_copy_per_variance():
    raw = folds(gen())[0]
    np.random.seed(0)
    f = folds(gen(noise=[0.0, 0.01]))[0]
    n = len(raw["Xtr"])
    np.testing.assert_array_equal(f["Xtr"][:n], raw["Xtr"])                     # variance 0: clean copy
    assert np.isclose((f["Xtr"][n:] - raw["Xtr"]).var(), 0.01, rtol=0.1)
    np.testing.assert_array_equal(f["ytr"], np.concatenate([raw["ytr"]] * 2))
    assert f["Xtr_val"].shape[0] == f["ytr_val"].shape[0] == 2 * (n + len(raw["Xv"]))


def test_lookback_columns_and_keep_id():
    g = gen(lookback=2, keep_id_col=True)   # the original raised TypeError for this combination
    m = g.df_master
    assert list(m.columns) == [f"feature_{i}" for i in range(LAGS)] + ["lookback_0", "lookback_1", "y", "window", "permno"]
    np.testing.assert_array_equal(m[["lookback_0", "lookback_1"]].to_numpy(), m[["feature_3", "feature_4"]].to_numpy())
    f = folds(g)[0]
    assert f["ytr"].shape[1] == 3


def test_window_column_round_trips_through_strings():
    g = gen()
    m = g.df_master.copy()
    m["window"] = m["window"].astype(str)          # e.g. after writing to CSV
    a, b = folds(g)[1], [dict(zip(range(20), f)) for f in g.folds(df_master=m)][1]
    np.testing.assert_array_equal(a["Xtr"], b[0])


def test_to_float_list_and_config_checks():
    assert wf.to_float_list("0.1") == [0.1]
    assert wf.to_float_list("[0.1, 0.2]") == [0.1, 0.2]
    assert wf.to_float_list(["[0.1]", 0.2, (0.3,)]) == [0.1, 0.2, 0.3]
    assert wf.to_float_list([]) == []
    with pytest.raises(ValueError):
        wf.WFConfig(lags=5, lookback=5)
    with pytest.raises(ValueError):
        gen(step=200)   # 600 + 200 + 200 days > 400 available: no folds
