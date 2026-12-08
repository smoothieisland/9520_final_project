"""Forecast models shared by all stocks (lags of stock i -> forecast for i): an MLP, and a
linear model (the same function class as the paper's OLS, but trained by an optimizer)."""

import torch
from torch import nn

HIDDEN = (32, 32)


class SharedMLP(nn.Module):
    """(days, n, p) features -> (days, n) forecast log variance.

    The raw network output is mapped to out_shift + out_scale * output, with the training
    target's mean and std, so the network itself works with unit-sized numbers; this is
    the same fixed reparameterization for every loss.
    """

    def __init__(self, p, hidden=HIDDEN, out_scale=1.0, out_shift=0.0):
        super().__init__()
        layers, width = [], p
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("out_scale", torch.tensor(float(out_scale)))
        self.register_buffer("out_shift", torch.tensor(float(out_shift)))

    def forward(self, x):
        return self.out_shift + self.out_scale * self.net(x).squeeze(-1)


class SharedLinear(SharedMLP):
    """Linear in the lags: SharedMLP with no hidden layers."""

    def __init__(self, p, out_scale=1.0, out_shift=0.0):
        super().__init__(p, hidden=(), out_scale=out_scale, out_shift=out_shift)


MODELS = {"mlp": SharedMLP, "linear": SharedLinear}


def make_model(name, p, out_scale=1.0, out_shift=0.0):
    if name not in MODELS:  # pretrained models; imported only when asked for
        import foundation
        return foundation.MODELS[name](p, out_scale=out_scale, out_shift=out_shift)
    return MODELS[name](p, out_scale=out_scale, out_shift=out_shift)
