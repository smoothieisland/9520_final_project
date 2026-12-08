"""Wrapper mechanics on stand-in networks, plus checks on the real pretrained weights that
are skipped where a model or its weights are not available (run them on the cluster)."""

import numpy as np
import pytest
import torch
from torch import nn

import foundation
import losses
import optim
import rules
import train
from model import make_model
from test_panel_2025 import build

P = 100
LOSSES = ("mse", "qlike", "pairwise", "dfl")
rng = np.random.default_rng(0)
MEAN, STD = -3 + 0.01 * rng.standard_normal(P), 1 + 0.01 * rng.standard_normal(P)


@pytest.fixture(autouse=True)
def scaler():
    foundation.set_scaler(MEAN, STD)


class Last(foundation.Pretrained):
    """Forecast = the most recent value (what the network sees), times a trainable 1."""

    def load(self):
        net = nn.Linear(1, 1, bias=False)
        nn.init.ones_(net.weight)
        return net

    def forecast(self, x):
        return self.net(x[:, -1:]).squeeze(-1)


def panel_day(days=2, n=150, seed=1):
    """(features, log variance lags, next-day log variance): AR(1) log variance."""
    r = np.random.default_rng(seed)
    lv = np.empty((days, n, P + 1))
    level = r.normal(-3, 0.6, (days, n))
    lv[..., 0] = level
    for t in range(1, P + 1):
        lv[..., t] = level + 0.85 * (lv[..., t - 1] - level) + 0.4 * r.standard_normal((days, n))
    x = (lv[..., :P] - MEAN) / STD
    return torch.tensor(x), lv[..., :P], torch.tensor(lv[..., P])


def test_wrapper_undoes_scaling_skips_missing_and_keeps_float32():
    x, lv, _ = panel_day()
    x[0, 3] = 0.0                  # no data at all
    x[1, 7, :40] = 0.0             # some lags missing
    m = Last(P, out_shift=-5.0).double()
    s = m(x)
    assert s.dtype == torch.float64 and s.shape == (2, 150) and next(m.parameters()).dtype == torch.float32
    assert s[0, 3] == -5.0 and s[1, 7] == -5.0
    ok = torch.ones_like(s, dtype=torch.bool)
    ok[0, 3] = ok[1, 7] = False
    np.testing.assert_allclose(s[ok].detach(), lv[..., -1][ok.numpy()], rtol=1e-5)
    raw = Last(P, raw=True)(x)
    np.testing.assert_allclose(raw[ok].detach(), lv[..., -1][ok.numpy()], rtol=1e-4)


def test_chunking_and_checkpointing_change_nothing(monkeypatch):
    x, _, y = panel_day()
    grads = []
    for chunk in (7, 10_000):
        monkeypatch.setattr(foundation, "CHUNK", chunk)
        m = Last(P)
        losses.mse(m(x), y).backward()
        with torch.no_grad():
            grads.append((m(x).numpy(), m.net.weight.grad.cpu().numpy().copy()))
    np.testing.assert_allclose(grads[0][0], grads[1][0])
    np.testing.assert_allclose(grads[0][1], grads[1][1], rtol=1e-5)


def test_runs_through_the_grids_training_loop(monkeypatch):
    d = build()
    foundation.set_scaler(d.x_mean, d.x_std)
    monkeypatch.setitem(foundation.MODELS, "stand_in", Last)
    r, tr, va, te = rules.BottomK(3), d.days("train"), d.days("val"), d.days("test")
    m = d.mask[te]
    for loss in LOSSES:
        kw = dict(max_epochs=2, patience=2, batch_days=32, model_name="stand_in", optimizer="adamw")
        zero, info = train.fit(d, loss, r, r, 0, tr, va, grid=[{"lr": 0.0, "weight_decay": 0.0}], **kw)
        assert info["param_dist"] == 0                      # lr = 0 is zero-shot
        np.testing.assert_allclose(train.predict(zero, d, te)[m], d.log_lags(te)[..., -1][m], rtol=1e-5)
        _, info = train.fit(d, loss, r, r, 0, tr, va, grid=[{"lr": 1e-2, "weight_decay": 0.0}], **kw)
        assert info["param_dist"] > 0 and np.isfinite(info["val_loss"])


def test_make_model_reaches_the_registry():
    assert foundation.MODELS["chronos_bolt_small"] is foundation.ChronosBoltSmall
    with pytest.raises(KeyError):
        make_model("no_such_model", P)


# --- real architectures -----------------------------------------------------------------

def _tiny_chronos():
    """Chronos-Bolt's real code with a small random network."""
    bolt = pytest.importorskip("chronos.chronos_bolt")
    from transformers import T5Config
    cfg = T5Config(d_model=32, d_kv=8, d_ff=64, num_layers=1, num_decoder_layers=1, num_heads=4, vocab_size=2,
                   pad_token_id=0, eos_token_id=1, decoder_start_token_id=0, dense_act_fn="relu", dropout_rate=0.1)
    cfg.chronos_config = dict(context_length=2048, prediction_length=64, input_patch_size=16, input_patch_stride=16,
                              quantiles=[0.1 * i for i in range(1, 10)], use_reg_token=True)
    cfg.chronos_config["quantiles"] = [round(q, 1) for q in cfg.chronos_config["quantiles"]]
    torch.manual_seed(0)
    return bolt.ChronosBoltModelForForecasting(cfg)


def _tiny_timesfm():
    if foundation.importlib.util.find_spec("timesfm") is None:
        pytest.skip("timesfm is not installed")
    mod = foundation.timesfm_decoder()
    torch.manual_seed(0)
    return mod.PatchedTimeSeriesDecoder(mod.TimesFMConfig(num_layers=1, hidden_size=32, intermediate_size=32, num_heads=2,
                                                          num_kv_heads=2, head_dim=16))


def _check_trains(m):
    """Gradients reach the weights; fitting one day for 50 steps lowers every loss."""
    x, _, y = panel_day(days=1)
    state = {k: v.clone() for k, v in m.state_dict().items()}
    loss_rule = rules.BottomK(30)
    for name in LOSSES:
        m.load_state_dict(state)
        m.eval()                                   # no dropout: the loss must fall on this day
        f = losses.make_loss(name, loss_rule, temperature=0.9)
        before = train._param_vector(m)
        opt = optim.make_optimizer("adamw", m, 1e-3 if sum(p.numel() for p in m.parameters()) < 1e6 else 1e-4, 0.0)
        hist = []
        for _ in range(50):
            opt.zero_grad()
            loss = f(m(x), y)
            loss.backward()
            opt.step()
            hist.append(float(loss))
        assert (train._param_vector(m) - before).norm() > 0, name
        assert np.isfinite(hist).all() and min(hist[-5:]) < hist[0], (name, hist[0], hist[-1])


def test_chronos_code_trains_and_ignores_a_shift(monkeypatch):
    net = _tiny_chronos()
    monkeypatch.setattr(foundation.ChronosBoltSmall, "load", lambda self: net)
    m = foundation.ChronosBoltSmall(P)
    x, lv, _ = panel_day()
    v = torch.tensor(lv[0], dtype=torch.float32, device=foundation.device())
    with torch.no_grad():                          # per-series scaling: adding 10 to a series adds 10 to its forecast
        np.testing.assert_allclose(m.forecast(v + 10).cpu().numpy(), m.forecast(v).cpu().numpy() + 10, atol=1e-3)
    _check_trains(m)


def test_timesfm_code_trains(monkeypatch):
    net = _tiny_timesfm()
    monkeypatch.setattr(foundation.TimesFM, "load", lambda self: net)
    _check_trains(foundation.TimesFM(P))


# --- real pretrained weights ------------------------------------------------------------

@pytest.mark.parametrize("name", ["chronos_bolt_small", "ttm_r2.1", "timesfm_1.0"])
def test_pretrained_zero_shot_is_sensible(name):
    try:
        m = foundation.MODELS[name](P)
    except Exception as e:  # noqa: BLE001  package or weights not available here
        pytest.skip(f"{type(e).__name__}: {str(e)[:120]}")
    x, lv, y = panel_day(days=4)
    with torch.no_grad():
        s = m(x).numpy()
    assert np.isfinite(s).all()
    y = y.numpy()
    nmse = ((s - y) ** 2).mean() / y.var()
    persistence = ((lv[..., -1] - y) ** 2).mean() / y.var()
    print(f"{name}: zero-shot NMSE {nmse:.3f}, persistence {persistence:.3f}")
    assert nmse < 1                                # better than predicting the mean
    if name != "timesfm_1.0" or torch.cuda.is_available():   # 200M parameters: GPU only
        _check_trains(m)
