import numpy as np
import pytest
import torch

import experiment
import rules
import train
from synth import make_panel, random_corr

D, _ = make_panel()
D20, _ = make_panel(lags=20)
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


@pytest.mark.parametrize("model_name", ["linear", "mlp", "cnn", "lstm"])
@pytest.mark.parametrize("optimizer", ["sgd", "sgdm", "adamw", "muon"])
def test_every_model_and_optimizer_trains(model_name, optimizer):
    lr = {"sgd": 1e-3, "sgdm": 1e-3, "adamw": 3e-3, "muon": 1e-2}[optimizer]
    d = D20 if model_name == "cnn" else D  # three kernel-8 convolutions need 16+ lags
    train_days, val_days = d.days("train", stride=2), d.days("val")
    model, info = train.fit(d, "mse", RULES["bottomk"], RULES["bottomk"], 0, train_days, val_days,
                            **{**FAST, "grid": [{"lr": lr, "weight_decay": 0.0}]},
                            model_name=model_name, optimizer=optimizer)
    assert info["model"] == model_name and info["optimizer"] == optimizer
    assert np.isfinite(info["val_loss"]) and info["param_dist"] > 0
    s = train.predict(model, d, val_days)
    assert s.dtype == np.float64 and np.isfinite(s[d.mask[val_days]]).all()


def test_sequence_models_train_in_float32_and_the_rest_in_float64():
    assert train.placement("lstm")[1] == torch.float32
    assert train.placement("mlp") == (torch.device("cpu"), torch.float64)


def test_diverging_grid_points_are_skipped():
    grid = [{"lr": 1e4, "weight_decay": 0.0}, {"lr": 1e-3, "weight_decay": 0.0}]
    _, info = train.fit(D, "mse", RULES["bottomk"], RULES["bottomk"], 0, TRAIN, VAL,
                        **{**FAST, "grid": grid}, optimizer="sgd")
    assert info["lr"] == 1e-3 and [d["lr"] for d in info["diverged"]] == [1e4]
    with pytest.raises(FloatingPointError):
        train.fit(D, "mse", RULES["bottomk"], RULES["bottomk"], 0, TRAIN, VAL,
                  **{**FAST, "grid": grid[:1]}, optimizer="sgd")


def test_block_batches_are_consecutive_runs_covering_almost_every_day():
    gen = torch.Generator().manual_seed(0)
    runs = train._batches(100, 16, gen, blocks=True)
    assert all((torch.diff(r) == 1).all() and 2 <= len(r) <= 16 for r in runs)
    covered = torch.cat(runs)
    assert len(set(covered.tolist())) == len(covered) >= 99  # at most one leftover day


def test_turnover_penalty_trains_and_lowers_turnover_pressure():
    rule = RULES["bottomk"]
    kw = {**FAST, "block_batches": True, "select_by": "val_net_sharpe"}
    m0, i0 = train.fit(D, "mse", rule, rule, 0, TRAIN, VAL, **kw)
    m1, i1 = train.fit(D, "mse", rule, rule, 0, TRAIN, VAL, turnover_lambda=10.0, **kw)
    assert i1["turnover_lambda"] == 10.0 and np.isfinite(i1["val_score"])
    import losses
    pen = lambda m: float(losses.turnover_penalty(torch.as_tensor(train.predict(m, D, VAL)),  # noqa: E731
                                                   torch.as_tensor(D.mask[VAL])))
    assert pen(m1) < pen(m0)


def test_penalty_scale_is_positive_and_finite():
    c = train.penalty_scale(D, "pairwise", RULES["bottomk"], RULES["bottomk"], TRAIN, VAL, block=16)
    assert np.isfinite(c) and c > 0
