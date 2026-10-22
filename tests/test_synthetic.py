import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import synthetic  # noqa: E402

CAL = data.calibrate()
N = 25


def small_seed(seed=0, t_train=960, t_test=20_000):
    return synthetic.generate_seed(seed, CAL, "linear", t_train=t_train, t_test=t_test)


def test_signal_centered_and_unit_spread():
    parts = small_seed()
    s = parts["s_test"]
    np.testing.assert_allclose(s.mean(axis=1), 0, atol=1e-12)
    assert abs((s ** 2).mean() - 1) < 0.02  # 20k months x 25 assets


def test_linear_kappa_matches_monte_carlo():
    rule = synthetic.LinearRule(np.random.default_rng(1))
    assert abs(synthetic.kappa_monte_carlo(rule, N) / rule.kappa(N) - 1) < 0.01


def test_noise_covariance_matches_sigma():
    noise = synthetic.draw_noise(np.random.default_rng(2), CAL, 200_000)
    S = np.cov(noise, rowvar=False)
    rel = np.linalg.norm(S - CAL["Sigma"]) / np.linalg.norm(CAL["Sigma"])
    assert rel < 0.02
    assert np.abs(noise.mean(axis=0)).max() < 4 * np.sqrt(np.diag(CAL["Sigma"]).max() / 200_000)


def test_realized_snr_matches_target():
    parts = small_seed()
    noise = synthetic.draw_noise(np.random.default_rng(3), CAL, 200_000)
    noise_cs = (synthetic.center(noise) ** 2).sum(axis=1).mean()
    for snr in (0.005, 0.02, 0.1, 0.5):
        c = CAL["sigma"] * np.sqrt(snr)
        signal_cs = (synthetic.center(c * parts["s_test"]) ** 2).sum(axis=1).mean()
        assert abs(signal_cs / noise_cs / snr - 1) < 0.03, snr


def test_deterministic_in_seed():
    a, b = small_seed(7, 100, 100), small_seed(7, 100, 100)
    for k in ("z_train", "s_train", "noise_train", "z_test", "s_test"):
        np.testing.assert_array_equal(a[k], b[k])
    c = small_seed(8, 100, 100)
    assert not np.allclose(a["z_train"], c["z_train"])


def test_streams_independent_of_sizes():
    # A longer training draw extends, rather than reshuffles, a shorter one.
    a, b = small_seed(4, 100, 50), small_seed(4, 960, 500)
    np.testing.assert_array_equal(a["z_train"], b["z_train"][:100])
    np.testing.assert_array_equal(a["noise_train"], b["noise_train"][:100])
    np.testing.assert_array_equal(a["z_test"], b["z_test"][:50])


def test_get_dataset_nesting_splits_and_snr():
    parts = small_seed(5, 960, 100)
    d60 = synthetic.get_dataset(5, 0.02, 60, cal=CAL, parts=parts)
    d960 = synthetic.get_dataset(5, 0.02, 960, cal=CAL, parts=parts)
    assert d60["x_train"].shape == (48, N, 5) and d60["x_val"].shape == (12, N, 5)
    assert d960["x_train"].shape == (768, N, 5) and d960["x_val"].shape == (192, N, 5)
    np.testing.assert_array_equal(d60["r_train"], d960["r_train"][:48])
    np.testing.assert_array_equal(d60["r_val"], d960["r_train"][48:60])

    hi = synthetic.get_dataset(5, 0.5, 60, cal=CAL, parts=parts)
    # Only c changes with SNR: same features, same noise.
    np.testing.assert_array_equal(hi["x_train"], d60["x_train"])
    np.testing.assert_allclose(hi["r_train"] - hi["mu_train"], d60["r_train"] - d60["mu_train"])
    np.testing.assert_allclose(hi["c"], CAL["sigma"] * np.sqrt(0.5))


def test_save_load_round_trip():
    parts = small_seed(6, 60, 40)
    with tempfile.TemporaryDirectory() as root:
        cal_path = data.save_calibration(CAL, Path(root) / "cal.json")
        synthetic.save_seed(parts, cal_path, root=root)
        back = synthetic.load_seed(6, root=root)
    for k in ("z_train", "s_train", "noise_train", "z_test", "s_test"):
        np.testing.assert_allclose(back[k], parts[k], rtol=1e-6, atol=1e-6)  # float32 storage
    assert back["meta"]["seed"] == 6 and back["meta"]["rule"] == "linear"
    assert len(back["meta"]["calibration_sha256"]) == 64
