"""Forecast models shared by all stocks (lags of stock i -> forecast for i): an MLP, and a
linear model (the same function class as the paper's OLS, but trained by an optimizer),
and the paper's sequence models, a 1-D CNN and an LSTM (finNN_code/src/models,
config/seed_runs/{cnn,lstm}_100_*.yaml), which read the 100 lags as a series."""

import torch
from torch import nn

HIDDEN = (32, 32)
SEQUENCE = ("cnn", "lstm")  # trained in float32, on a GPU when one is available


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

    def forward(self, x, mask=None):
        return self.out_shift + self.out_scale * self.net(x).squeeze(-1)


class SharedLinear(SharedMLP):
    """Linear in the lags: SharedMLP with no hidden layers."""

    def __init__(self, p, out_scale=1.0, out_shift=0.0):
        super().__init__(p, hidden=(), out_scale=out_scale, out_shift=out_shift)


def _head(width, hidden):
    layers = []
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, 1))


class _SharedSequence(nn.Module):
    """(days, n, p) features -> (days, n) forecast log variance, for a network `body` that
    maps (rows, p) lag series to (rows,). With a mask, only eligible stocks are evaluated
    (the others get out_shift), which most of the cost of these models would otherwise go to.
    Output scaling as in SharedMLP."""

    predict_days = 8  # days per forward pass at prediction time (an LSTM's memory grows with rows)

    def __init__(self, out_scale=1.0, out_shift=0.0):
        super().__init__()
        self.register_buffer("out_scale", torch.tensor(float(out_scale)))
        self.register_buffer("out_shift", torch.tensor(float(out_shift)))

    def forward(self, x, mask=None):
        flat = x.reshape(-1, x.shape[-1])
        if mask is None:
            out = self.body(flat)
        else:
            rows = mask.reshape(-1)
            out = flat.new_zeros(flat.shape[0]).masked_scatter(rows, self.body(flat[rows]))
        return self.out_shift + self.out_scale * out.reshape(x.shape[:-1])


class SharedCNN(_SharedSequence):
    """The paper's CNN: three Conv1d blocks (64, 128, 256 channels, kernel 8, padding 1,
    ReLU, no batch norm), adaptive average pooling to 16 positions, then a 512-256 ReLU head.
    Lengths for p = 100: 100 -> 95 -> 90 -> 85 -> 16."""

    def __init__(self, p, channels=(64, 128, 256), kernel=8, padding=1, pool=16,
                 hidden=(512, 256), out_scale=1.0, out_shift=0.0):
        super().__init__(out_scale, out_shift)
        layers, width = [], 1
        for c in channels:
            layers += [nn.Conv1d(width, c, kernel, padding=padding), nn.ReLU()]
            width = c
        self.conv = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(pool))
        self.head = _head(width * pool, hidden)

    def body(self, z):
        return self.head(self.conv(z.unsqueeze(1)).flatten(1)).squeeze(-1)


class SharedLSTM(_SharedSequence):
    """The paper's LSTM: two stacked single-layer LSTMs of 256 units, read oldest lag first,
    the last hidden state into a 512-256 ReLU head. Initialization as theirs: orthogonal
    recurrent weights, Xavier input weights, zero biases except the forget-gate slice of
    each bias vector, set to 1."""

    def __init__(self, p, hidden_sizes=(256, 256), hidden=(512, 256), out_scale=1.0,
                 out_shift=0.0):
        super().__init__(out_scale, out_shift)
        self.lstms, width = nn.ModuleList(), 1
        for h in hidden_sizes:
            lstm = nn.LSTM(width, h, batch_first=True)
            for name, w in lstm.named_parameters():
                if "weight_hh" in name:
                    nn.init.orthogonal_(w)
                elif "weight_ih" in name:
                    nn.init.xavier_uniform_(w)
                else:  # gate order i, f, g, o
                    with torch.no_grad():
                        w.zero_()
                        w[h:2 * h] = 1.0
            self.lstms.append(lstm)
            width = h
        self.head = _head(width, hidden)

    def body(self, z):
        seq = z.unsqueeze(-1)
        for lstm in self.lstms:
            seq, _ = lstm(seq)
        return self.head(seq[:, -1]).squeeze(-1)


MODELS = {"mlp": SharedMLP, "linear": SharedLinear, "cnn": SharedCNN, "lstm": SharedLSTM}


def make_model(name, p, out_scale=1.0, out_shift=0.0):
    if name not in MODELS:  # pretrained models; imported only when asked for
        import foundation
        return foundation.MODELS[name](p, out_scale=out_scale, out_shift=out_shift)
    return MODELS[name](p, out_scale=out_scale, out_shift=out_shift)
