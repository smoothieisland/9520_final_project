import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import experiment  # noqa: E402
import synthetic  # noqa: E402
import train  # noqa: E402
from model import SharedMLP  # noqa: E402

CAL = data.calibrate()
PARTS = synthetic.generate_seed(0, CAL, t_train=120, t_test=500)
FAST = {"grid": [{"lr": 3e-3, "weight_decay": 1e-5}], "max_epochs": 3, "patience": 2}


def run(rule, loss, **kw):
    cfg = {"seed": 0, "snr": 0.1, "T": 60, "rule": rule, "loss": loss}
    return experiment.run_one(cfg, CAL, PARTS, **FAST, **kw)


def test_run_one_reports_all_metrics():
    for rule in ("topk", "mvo"):
        for loss in ("mse", "listmle", "dfl"):
            out = run(rule, loss)
            for key in ("test_regret", "test_norm_regret", "test_oracle_edge", "test_cs_mse",
                        "test_rank_corr", "train_regret", "val_loss", "best_epoch"):
                assert np.isfinite(out[key]), (rule, loss, key)
            assert out["test_regret"] >= 0
            if rule == "topk":
                np.testing.assert_allclose(out["test_selection_error"], out["test_regret"])
            else:
                assert out["scale_a"] in train.SCALE_GRID and out["test_cal_regret"] >= 0


def test_runs_are_deterministic():
    a, b = run("topk", "dfl"), run("topk", "dfl")
    assert a["test_regret"] == b["test_regret"] and a["val_loss"] == b["val_loss"]


def test_losses_share_initialization():
    # Same (seed, T) -> same initial network for every loss, so comparisons are paired.
    seed = experiment.init_seed(0, 60)
    nets = []
    for _ in range(2):
        torch.manual_seed(seed)
        nets.append(SharedMLP(5).double())
    for p, q in zip(nets[0].parameters(), nets[1].parameters()):
        assert torch.equal(p, q)
    assert experiment.init_seed(0, 60) != experiment.init_seed(1, 60)
    assert experiment.init_seed(0, 60) != experiment.init_seed(0, 240)
