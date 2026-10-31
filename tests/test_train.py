import numpy as np
import pytest

import experiment
import rules
import train
from synth import make_panel, random_corr

D, _ = make_panel()
TRAIN, VAL = D.days("train", stride=2), D.days("val")
FAST = {"grid": [{"lr": 3e-3, "weight_decay": 1e-5}], "max_epochs": 3, "patience": 2, "batch_days": 16}
RULES = {"bottomk": rules.BottomK(3), "minvar": rules.MinVar(random_corr(D.mask.shape[1]))}


@pytest.mark.parametrize("rule_name", ["bottomk", "minvar"])
@pytest.mark.parametrize("loss", ["mse", "qlike", "pairwise", "listmle", "dfl"])
def test_fit_runs_and_is_reproducible(rule_name, loss):
    rule = RULES[rule_name]
    model, info = train.fit(D, loss, rule, rule, 0, TRAIN, VAL, **FAST)
    assert np.isfinite(info["val_loss"]) and np.isfinite(info["val_utility"])
    assert 1 <= info["best_epoch"] <= 3
    s = train.predict(model, D, VAL)
    assert s.shape == D.mask[VAL].shape and np.isfinite(s).all()
    _, info2 = train.fit(D, loss, rule, rule, 0, TRAIN, VAL, **FAST)
    assert info2["val_loss"] == info["val_loss"]


def test_mse_training_learns_volatility():
    model, _ = train.fit(D, "mse", RULES["bottomk"], RULES["bottomk"], 0, TRAIN, VAL,
                         **{**FAST, "max_epochs": 30, "patience": 30})
    m = D.mask[VAL]
    err = np.mean((train.predict(model, D, VAL) - D.target(VAL))[m] ** 2)
    assert err < np.var(D.target(VAL)[m]) / 2


def test_calibrate_power():
    rule = RULES["minvar"]
    days = VAL[:20]
    sig = np.exp(D.target(days) / 2)
    m = D.mask[days]
    assert train.calibrate_power(rule, sig, sig, m) == 1.0  # the oracle needs no change
    g = train.calibrate_power(rule, sig ** 3, sig, m)  # too dispersed: shrink
    assert g < 1


def test_evaluate_reports_every_metric():
    s_hat = D.past_log_mean(D.days("test"), D.h)
    days = D.days("test")
    out = experiment.evaluate(RULES["bottomk"], D, s_hat, days, "test_")
    for key in ("regret", "norm_regret", "nmse", "qlike", "rank_corr", "selection_error",
                "turnover", "ann_vol", "sharpe", "net_ann_return"):
        assert np.isfinite(out[f"test_{key}"]), key
    assert out["test_net_ann_return"] < out["test_ann_return"]
    np.testing.assert_allclose(out["test_selection_error"], out["test_regret"])
    out = experiment.evaluate(RULES["minvar"], D, s_hat, days, "x_", prediction=False)
    assert "x_nmse" not in out and np.isfinite(out["x_turnover"])


@pytest.mark.parametrize("model_name", ["linear", "mlp"])
@pytest.mark.parametrize("optimizer", ["sgd", "sgdm", "adamw", "muon"])
def test_every_model_and_optimizer_trains(model_name, optimizer):
    lr = {"sgd": 1e-3, "sgdm": 1e-3, "adamw": 3e-3, "muon": 1e-2}[optimizer]
    model, info = train.fit(D, "mse", RULES["bottomk"], RULES["bottomk"], 0, TRAIN, VAL,
                            **{**FAST, "grid": [{"lr": lr, "weight_decay": 0.0}]},
                            model_name=model_name, optimizer=optimizer)
    assert info["model"] == model_name and info["optimizer"] == optimizer
    assert np.isfinite(info["val_loss"]) and info["param_dist"] > 0


def test_diverging_grid_points_are_skipped():
    grid = [{"lr": 1e4, "weight_decay": 0.0}, {"lr": 1e-3, "weight_decay": 0.0}]
    _, info = train.fit(D, "mse", RULES["bottomk"], RULES["bottomk"], 0, TRAIN, VAL,
                        **{**FAST, "grid": grid}, optimizer="sgd")
    assert info["lr"] == 1e-3 and [d["lr"] for d in info["diverged"]] == [1e4]
    with pytest.raises(FloatingPointError):
        train.fit(D, "mse", RULES["bottomk"], RULES["bottomk"], 0, TRAIN, VAL,
                  **{**FAST, "grid": grid[:1]}, optimizer="sgd")
