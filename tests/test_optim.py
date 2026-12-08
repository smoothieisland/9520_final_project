import numpy as np
import pytest
import torch

import optim
from model import make_model


def test_newton_schulz_is_nearly_orthogonal():
    G = torch.randn(32, 100, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    O = optim.newton_schulz(G)
    sv = torch.linalg.svdvals(O)
    assert sv.min() > 0.5 and sv.max() < 1.3  # the quintic iteration lands near 1, not at 1
    u, _, vt = torch.linalg.svd(G, full_matrices=False)
    assert torch.nn.functional.cosine_similarity(O.flatten(), (u @ vt).flatten(), dim=0) > 0.95
    row = torch.randn(1, 50, dtype=torch.float64)
    assert 0.5 < optim.newton_schulz(row).norm().item() < 1.3  # a normalized row, up to the same factor
    assert optim.newton_schulz(G.T).shape == (100, 32)


@pytest.mark.parametrize("name", optim.OPTIMIZERS)
@pytest.mark.parametrize("model_name", ["linear", "mlp"])
def test_every_optimizer_fits_a_linear_target(name, model_name):
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, 10, 8, dtype=torch.float64, generator=gen)
    y = x @ torch.linspace(-1, 1, 8, dtype=torch.float64)
    torch.manual_seed(0)
    model = make_model(model_name, 8).double()
    lr = {"sgd": 0.05, "sgdm": 0.02, "adamw": 0.01, "muon": 0.02}[name]
    opt = optim.make_optimizer(name, model, lr, weight_decay=1e-4)
    loss = lambda: ((model(x) - y) ** 2).mean()  # noqa: E731
    start = loss().item()
    for _ in range(300):
        opt.zero_grad()
        loss().backward()
        opt.step()
    assert loss().item() < 0.1 * start


def test_muon_splits_matrices_from_biases():
    model = make_model("mlp", 8).double()
    opt = optim.make_optimizer("muon", model, 0.02)
    muon, adam = opt.opts
    assert all(p.ndim == 2 for g in muon.param_groups for p in g["params"])
    assert all(p.ndim == 1 for g in adam.param_groups for p in g["params"])
    assert adam.param_groups[0]["lr"] == optim.AUX_LR
    with pytest.raises(ValueError):
        optim.make_optimizer("lbfgs", model, 0.1)


def test_muon_takes_conv_kernels_and_lstm_gates_as_matrices():
    for name in ("cnn", "lstm"):
        model = make_model(name, 100)
        muon, adam = optim.make_optimizer("muon", model, 0.02).opts
        on_muon = {id(p) for g in muon.param_groups for p in g["params"]}
        for pname, p in model.named_parameters():
            assert (id(p) in on_muon) == (p.ndim >= 2), pname
    model = make_model("cnn", 100)
    x = torch.randn(2, 3, 100)
    opt = optim.make_optimizer("muon", model, 0.02)
    before = model.conv[0].weight.detach().clone()
    model(x).pow(2).mean().backward()
    opt.step()
    assert model.conv[0].weight.shape == before.shape
    assert not torch.equal(model.conv[0].weight, before)


def test_linear_model_is_affine_in_lags():
    m = make_model("linear", 5, out_scale=2.0, out_shift=-3.0).double()
    x = torch.randn(3, 4, 5, dtype=torch.float64)
    w, b = m.net[0].weight[0], m.net[0].bias[0]
    torch.testing.assert_close(m(x), -3.0 + 2.0 * (x @ w + b))
