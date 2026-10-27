"""Training: fit one model for one (data, loss, rule), with validation-based selection.

Every loss gets the same network, features, splits, hyperparameter grid, and selection
rule (plan.tex: comparable tuning budgets). Epochs and hyperparameters are chosen on the
validation set by `select_by`:
  "own_loss"    : the loss's own validation loss (for QP regret this is minus the
                  validation realized utility)
  "val_utility" : the decision rule's validation realized utility, for every loss alike
Both are recorded either way.
"""

import copy

import numpy as np
import torch

import losses
import metrics
from model import SharedMLP

HPARAM_GRID = [{"lr": lr, "weight_decay": wd} for lr in (1e-3, 3e-3) for wd in (1e-5, 1e-3)]
MAX_EPOCHS = 200
PATIENCE = 20
BATCH_MONTHS = 32
SELECT_BY = "own_loss"
SCALE_GRID = tuple(2.0 ** j for j in range(-6, 7))  # MVO score-scale calibration a


def _t(a):
    return torch.as_tensor(a, dtype=torch.float64)


def predict(model, x):
    with torch.no_grad():
        return model(_t(x)).numpy()


def _fit_one(d, loss_fn, rule, hp, init_seed, out_scale, max_epochs, patience, batch_months,
             select_by):
    torch.manual_seed(init_seed)
    model = SharedMLP(d["x_train"].shape[-1], out_scale=out_scale).double()
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    gen = torch.Generator().manual_seed(init_seed)
    x, r = _t(d["x_train"]), _t(d["r_train"])
    x_val, r_val = _t(d["x_val"]), _t(d["r_val"])

    best = {"score": -np.inf}
    since_best = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(x), generator=gen).split(batch_months):
            opt.zero_grad()
            loss_fn(model(x[idx]), r[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            s_val = model(x_val)
            val_loss = float(loss_fn(s_val, r_val))
        val_u = metrics.realized_utility(rule, s_val.numpy(), d["r_val"])
        score = -val_loss if select_by == "own_loss" else val_u
        if score > best["score"]:
            best = {"score": score, "val_utility": val_u, "val_loss": val_loss, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    best["epochs_run"] = epoch
    model.load_state_dict(best.pop("state"))
    return model, best


def fit(d, loss_name, rule, init_seed, select_by=SELECT_BY, grid=HPARAM_GRID,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_months=BATCH_MONTHS):
    """Train over the hyperparameter grid; return the best model and a record of the search.

    init_seed fixes the network initialization and minibatch order; use the same value for
    every loss so loss comparisons are paired.
    """
    out_scale = float(losses.center(_t(d["r_train"])).std())
    n = d["r_train"].shape[-1]
    loss_fn = losses.make_loss(loss_name, rule, n, temperature=out_scale)
    results = []
    for hp in grid:
        model, rec = _fit_one(d, loss_fn, rule, hp, init_seed, out_scale,
                              max_epochs, patience, batch_months, select_by)
        results.append((rec["score"], hp, rec, model))
    _, hp, rec, model = max(results, key=lambda t: t[0])
    info = {**hp, "select_by": select_by, "best_epoch": rec["epoch"], "epochs_run": rec["epochs_run"],
            "val_utility": rec["val_utility"], "val_loss": rec["val_loss"], "out_scale": out_scale,
            "grid": [{**h, "val_utility": r["val_utility"], "val_loss": r["val_loss"],
                      "best_epoch": r["epoch"]} for _, h, r, _ in results]}
    return model, info


def calibrate_scale(rule, scores_val, r_val, grid=SCALE_GRID):
    """Score scale a maximizing validation realized utility (plan.tex, MVO diagnostic).

    By P2, rescaling scores by a is the same as acting with risk aversion lam / a.
    Ties go to the a closest to 1 (on a log scale).
    """
    utils = [metrics.realized_utility(rule, a * scores_val, r_val) for a in grid]
    best = max(utils)
    return min((a for a, u in zip(grid, utils) if u == best), key=lambda a: abs(np.log(a)))
