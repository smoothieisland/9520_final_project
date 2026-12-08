"""Optimizers compared in the main grid: SGD, SGD with momentum, AdamW, and Muon.

Each adds one mechanism to the update: SGD -> momentum (velocity) -> AdamW (per-coordinate
adaptive step sizes, decoupled weight decay) -> Muon (orthogonalized updates for weight
matrices). Weight decay is L2 (coupled) for SGD and SGD with momentum, as torch.optim.SGD
implements it, and decoupled for AdamW and Muon.

Muon (Jordan et al. 2024) is not in torch 2.6, so it is implemented here. It updates every
weight matrix with the orthogonalized (Newton-Schulz) momentum; biases go to AdamW at a
fixed learning rate AUX_LR, the usual split. A convolution kernel (out x in x width) is
treated as the out x (in * width) matrix, as in the reference implementation, and an
LSTM's stacked gate matrices as one matrix. For a 1 x p matrix (the linear model, and the
MLP's output layer) the orthogonalized update is the momentum divided by its norm, so on
the linear model Muon is normalized SGD with Nesterov momentum.
"""

import torch

OPTIMIZERS = ("sgd", "sgdm", "adamw", "muon")
MOMENTUM = 0.9
AUX_LR = 1e-3  # AdamW learning rate for Muon's non-matrix parameters


def newton_schulz(G, steps=5):
    """Approximate U V' of G = U S V' (Jordan et al.'s quintic iteration)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    """Muon for matrix parameters (2-D, or higher-D flattened to rows x rest): Nesterov
    momentum, orthogonalized, scaled by sqrt(max(1, rows / cols)), with decoupled weight
    decay."""

    def __init__(self, params, lr, momentum=0.95, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                      ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(p))
                buf.mul_(mu).add_(p.grad)
                g = (p.grad + mu * buf).reshape(p.shape[0], -1)
                o = newton_schulz(g, group["ns_steps"])
                o *= max(1.0, g.shape[0] / g.shape[1]) ** 0.5
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(o.view_as(p), alpha=-lr)


class _Joint:
    """Several optimizers stepped together."""

    def __init__(self, *opts):
        self.opts = opts

    def zero_grad(self):
        for o in self.opts:
            o.zero_grad()

    def step(self):
        for o in self.opts:
            o.step()


def make_optimizer(name, model, lr, weight_decay=0.0):
    params = list(model.parameters())
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    if name == "sgdm":
        return torch.optim.SGD(params, lr=lr, momentum=MOMENTUM, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "muon":
        mats = [p for p in params if p.ndim >= 2]
        rest = [p for p in params if p.ndim < 2]
        return _Joint(Muon(mats, lr=lr, weight_decay=weight_decay),
                      torch.optim.AdamW(rest, lr=AUX_LR, weight_decay=0.0))
    raise ValueError(f"unknown optimizer {name!r}")
