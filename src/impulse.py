"""Impulse responses of a trained forecaster (Cortesi et al. 2026, Section 2.3).

  surface   R(k, delta): the forecast when lag k is set to delta (in the training scaler's
            standard deviations) and every other lag is at its training mean (0 after
            z-scoring). k = 0..p-1 runs oldest to most recent (features are oldest first),
            delta over DELTAS. Shape (len(DELTAS), p).
  realistic the forecast change when delta is added to today's lag (the most recent) of the
            actual test inputs, averaged over eligible stocks and every REAL_STRIDE-th test
            day. Shape (len(REAL_DELTAS),).

Both are raw model outputs; the run's validation calibration (cal_a, cal_b) puts them in
log-variance units, which is needed to compare losses that do not learn the level or scale.
save() writes <name>.npz (and <name>.pt, the weights) to a directory.
"""

from pathlib import Path

import numpy as np
import torch

DELTAS = np.round(np.linspace(-4, 4, 41), 6)        # steps of 0.2
REAL_DELTAS = np.round(np.linspace(-4, 4, 17), 6)   # steps of 0.5
REAL_STRIDE = 10
MAX_SAVED_PARAMS = 10_000_000                       # weights saved only below this size


def probe_inputs(p, deltas=DELTAS):
    """(len(deltas) * p, p): row j * p + k has deltas[j] at lag k and 0 elsewhere."""
    x = np.zeros((len(deltas), p, p))
    x[:, np.arange(p), np.arange(p)] = np.asarray(deltas)[:, None]
    return x.reshape(-1, p)


def _forward(model, x, mask=None):
    """model on (days, n, p) numpy features -> (days, n) numpy, in the model's dtype and device."""
    w = next(model.parameters())
    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=w.dtype, device=w.device)
        m = None if mask is None else torch.as_tensor(mask, device=w.device)
        return model(xt, m).double().cpu().numpy()


def surface(model, p, deltas=DELTAS, chunk=1024):
    rows = probe_inputs(p, deltas)
    out = np.concatenate([_forward(model, rows[None, i:i + chunk])[0] for i in range(0, len(rows), chunk)])
    return out.reshape(len(deltas), p)


def realistic(model, data, days, deltas=REAL_DELTAS, stride=REAL_STRIDE, chunk=8):
    days = np.asarray(days)[::stride]
    total, n = np.zeros(len(deltas)), 0
    for i in range(0, len(days), chunk):
        d = days[i:i + chunk]
        x, m = data.features(d), data.mask[d]
        base = _forward(model, x, m)
        for j, delta in enumerate(deltas):
            xs = x.copy()
            xs[..., -1] += delta
            total[j] += (_forward(model, xs, m) - base)[m].sum()
        n += m.sum()
    return total / n


def save(model, data, test_days, directory, name):
    """Write the surface and realistic response of a trained model; returns the npz name."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.eval()
    p = data.features(test_days[:1]).shape[-1]
    np.savez(directory / f"{name}.npz", deltas=DELTAS, surface=surface(model, p),
             real_deltas=REAL_DELTAS, realistic=realistic(model, data, test_days))
    if sum(q.numel() for q in model.parameters()) < MAX_SAVED_PARAMS:
        torch.save(model.state_dict(), directory / f"{name}.pt")
    return f"{name}.npz"
