"""shap_lags.py: DeepSHAP is exact for linear and ReLU networks, and rows follow the paper's order."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import shap_lags  # noqa: E402
from model import SharedLinear, SharedLSTM, SharedMLP  # noqa: E402


def data(seed=0, n=12, p=6):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, p)), rng.normal(size=(5, p))


def test_linear_is_closed_form():
    torch.manual_seed(0)
    m = SharedLinear(6, out_scale=1.3, out_shift=-3.0).double().eval()
    bg, ex = data()
    phi, ev, fx, err, notes = shap_lags.deep_shap(m, bg, ex)
    beta = 1.3 * m.net[0].weight.detach().numpy()[0]
    np.testing.assert_allclose(phi, beta * (ex - bg.mean(0)), atol=1e-10)
    assert err < 1e-10 and not notes


def test_relu_mlp_adds_up():
    torch.manual_seed(1)
    m = SharedMLP(6, out_scale=1.1, out_shift=-3.0).double().eval()
    bg, ex = data(1)
    phi, ev, fx, err, notes = shap_lags.deep_shap(m, bg, ex)
    with torch.no_grad():
        mean_bg = m(torch.as_tensor(bg)).mean().item()
    assert abs(ev - mean_bg) < 1e-10 and err < 1e-8 and not notes


def test_lstm_is_flagged():
    torch.manual_seed(2)
    m = SharedLSTM(6, hidden_sizes=(4,), hidden=(4,)).eval()
    bg, ex = data(2)
    *_, notes = shap_lags.deep_shap(m, bg.astype(np.float32), ex.astype(np.float32))
    assert any("LSTM" in s for s in notes)


class FakeData:
    def __init__(self, T=30, N=4, p=5, seed=0):
        rng = np.random.default_rng(seed)
        self.logv = rng.normal(-3, 1, size=(T, N))
        self.logv[3, 2] = np.nan
        self.x_mean, self.x_std = rng.normal(-3, 0.1, size=p), rng.uniform(1, 1.2, size=p)
        self.permnos = np.array([101, 202, 303, 404])


def test_rows_follow_the_cache_order():
    d = FakeData()
    cache = {"train_permno": np.array([303, 101, 303, 303]), "train_target_t": np.array([10, 7, 26, 6])}
    t, j = shap_lags.paper_rows("train", d, cache)
    assert list(t) == [9, 6, 25, 5] and list(j) == [2, 0, 2, 2]
    x = shap_lags.features(d, t, j)
    want = (d.logv[5:10, 2] - d.x_mean) / d.x_std          # decision day 9, lags 5..9, oldest first
    np.testing.assert_allclose(x[0], want, rtol=1e-6)
    assert x[3][2] == 0.0 and np.isfinite(x).all()          # missing lag (day 3) -> 0, as panel.features
    assert x.dtype == np.float32
