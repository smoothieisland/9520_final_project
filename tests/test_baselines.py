import numpy as np

import baselines
from synth import make_panel

D, _ = make_panel()
TRAIN = D.days("train")


def _stacked(feature_fn, days):
    m = D.mask[days]
    return feature_fn(D, days)[m], D.target(days)[m]


def test_trailing_is_log_mean_of_last_h_days():
    days = D.days("test")
    pred = baselines.fit("trailing", D, TRAIN)(D, days)
    np.testing.assert_allclose(pred, D.past_log_mean(days, D.h))


def test_ols_and_har_match_lstsq_on_stacked_rows():
    for name, fn in (("ols", baselines._ols_features), ("har", baselines._har_features)):
        X, y = _stacked(fn, TRAIN)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        days = D.days("val")
        pred = baselines.fit(name, D, TRAIN)(D, days)
        m = D.mask[days]
        np.testing.assert_allclose(pred[m], fn(D, days)[m] @ beta, rtol=1e-8)


def test_learned_baselines_beat_trailing_on_persistent_data():
    days, m = D.days("test"), D.mask[D.days("test")]
    y = D.target(days)
    err = {n: np.mean((baselines.fit(n, D, TRAIN)(D, days) - y)[m] ** 2) for n in baselines.BASELINES}
    assert err["har"] < err["trailing"] and err["ols"] < err["trailing"]
