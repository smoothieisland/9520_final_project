import json

import numpy as np
import torch

import experiment
import foundation
import panel_2025
import save_finetuned
import train
from test_foundation import Last
from test_panel_2025 import build

D = build()


def _sweep(tmp_path, monkeypatch):
    """A tiny fine-tuning sweep of a stand-in pretrained model, written as grid_sweep.py would."""
    monkeypatch.setitem(panel_2025._CACHE, "panel", D)
    monkeypatch.setitem(foundation.MODELS, "stand_in", Last)
    foundation.set_scaler(D.x_mean, D.x_std)
    d = tmp_path / "results" / "fm"
    fit = {"max_epochs": 2, "patience": 2, "batch_days": 32}
    base = {"h": 1, "rule": "bottomk", "k": 3, "pipeline": "test2025", "forecast_dir": str(d / "forecasts"),
            "model": "stand_in", "optimizer": "adamw", "loss": "mse", "weight_decay": 0.0}
    tune = [experiment.run_one({"seed": 0, **base, "lr": lr}, **fit) for lr in (0.0, 1e-3, 1e-2)]
    best = min(tune[1:], key=lambda r: r["val_loss"])
    seeds = [experiment.run_one({"seed": 1, **base, "lr": best["lr"]}, **fit)]
    for name, rs in (("tune", tune), ("seeds", seeds)):
        (d / f"{name}.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "grid"}) + "\n" for r in rs))
    (d / "config.json").write_text(json.dumps({"name": "fm", "fit": fit}))
    return d, fit, best


def test_retrains_the_chosen_run_and_saves_weights_that_reload(tmp_path, monkeypatch):
    d, fit, best = _sweep(tmp_path, monkeypatch)
    runs = save_finetuned.chosen("fm", [0, 1], tmp_path)
    assert sorted(r["seed"] for r in runs) == [0, 1] and {r["lr"] for r in runs} == {best["lr"]}   # not zero-shot
    rec = save_finetuned.save_run(runs[0], d / "weights", fit)
    assert rec["status"] == "ok"
    a = rec["test_forecasts_vs_original"]
    assert a["max_abs_diff"] < 1e-5 and a["bottom_k_overlap"] == 1     # CPU training repeats exactly
    assert rec["retrained"]["best_epoch"] == rec["original"]["best_epoch"]
    np.testing.assert_allclose(rec["retrained"]["val_loss"], rec["original"]["val_loss"], rtol=1e-6)

    m = save_finetuned.load(d / "weights" / rec["weights"])
    days = D.days("test")
    s = train.predict(m, D, days)
    saved = np.load(d / "weights" / rec["forecasts"])
    ok = np.isfinite(saved)
    np.testing.assert_allclose(s[ok], saved[ok], rtol=1e-5)
    assert float(m.net.weight) != 1.0                                  # the fine-tuned weight, not the pretrained one
    assert save_finetuned.save_run(runs[0], d / "weights", fit) is None  # resumes: skipped once saved


def test_keep_models_restores_train_fit():
    original, kept = train.fit, []
    with save_finetuned.keep_models(kept):
        assert train.fit is not original
    assert train.fit is original


def test_agreement():
    r = np.random.default_rng(0)
    a = r.standard_normal((4, 50))
    a[0, 3] = np.nan
    same = save_finetuned.agreement(a, a.copy(), k=10)
    assert same == {"max_abs_diff": 0.0, "corr": 1.0, "bottom_k_overlap": 1.0}
    flipped = save_finetuned.agreement(a, -a, k=10)
    assert flipped["corr"] < -0.99 and flipped["bottom_k_overlap"] == 0


def test_state_dict_round_trip_keeps_float32():
    foundation.set_scaler(D.x_mean, D.x_std)
    m = Last(D.lags)
    with torch.no_grad():
        m.net.weight.fill_(0.5)
    m2 = Last(D.lags)
    m2.load_state_dict(m.state_dict())
    assert float(m2.net.weight) == 0.5 and m2.net.weight.dtype == torch.float32
