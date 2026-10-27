"""Score model: one small MLP shared by all assets (features of asset i -> score of asset i)."""

import torch
from torch import nn

HIDDEN = (32, 32)


class SharedMLP(nn.Module):
    """(months, n, p) features -> (months, n) scores, in return units.

    The raw network output is multiplied by a fixed `out_scale` (the training returns'
    cross-sectional standard deviation) so the network itself works with unit-sized
    numbers; this is the same fixed reparameterization for every loss.
    """

    def __init__(self, p, hidden=HIDDEN, out_scale=1.0):
        super().__init__()
        layers, width = [], p
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("out_scale", torch.tensor(float(out_scale)))

    def forward(self, x):
        return self.out_scale * self.net(x).squeeze(-1)
