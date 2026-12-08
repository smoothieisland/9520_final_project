"""impulse.py: on a linear model the surface and realistic response are known exactly."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import impulse  # noqa: E402
from model import SharedLinear, SharedMLP  # noqa: E402


class FakeData:
    def __init__(self, days=30, n=7, p=5, seed=0):
        rng = np.random.default_rng(seed)
        self.x = rng.normal(size=(days, n, p))
        self.mask = rng.random((days, n)) < 0.8

    def features(self, days):
        return self.x[days]


def linear(p, seed=0):
    torch.manual_seed(seed)
    m = SharedLinear(p, out_scale=1.3, out_shift=-3.0).double()
    w = m.net[0].weight.detach().numpy()[0]
    c = -3.0 + 1.3 * m.net[0].bias.item()
    return m, c, 1.3 * w


def test_probe_inputs_one_lag_each():
    x = impulse.probe_inputs(4, deltas=[-1.0, 2.0])
    assert x.shape == (8, 4)
    assert (np.count_nonzero(x, axis=1) == 1).all()
    assert x[1 * 4 + 3, 3] == 2.0 and x[0 * 4 + 2, 2] == -1.0


def test_linear_surface_is_exact():
    m, c, beta = linear(5)
    s = impulse.surface(m, 5)
    assert s.shape == (len(impulse.DELTAS), 5)
    np.testing.assert_allclose(s, c + impulse.DELTAS[:, None] * beta[None, :], atol=1e-12)


def test_linear_realistic_is_today_weight():
    m, _, beta = linear(5)
    data = FakeData(p=5)
    r = impulse.realistic(m, data, np.arange(30), stride=3)
    np.testing.assert_allclose(r, beta[-1] * impulse.REAL_DELTAS, atol=1e-12)


def test_mlp_surface_passes_through_baseline_at_zero():
    torch.manual_seed(1)
    m = SharedMLP(6).double()
    s = impulse.surface(m, 6)
    zero = int(np.flatnonzero(impulse.DELTAS == 0)[0])
    np.testing.assert_allclose(s[zero], s[zero, 0])  # delta = 0 is the all-mean input at every lag


def test_save_writes_npz_and_weights(tmp_path):
    m, _, _ = linear(5)
    name = impulse.save(m, FakeData(p=5), np.arange(30), tmp_path, "run")
    z = np.load(tmp_path / name)
    assert z["surface"].shape == (len(impulse.DELTAS), 5)
    assert (tmp_path / "run.pt").exists()
