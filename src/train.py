"""Training: fit one model for one (panel, loss, rule), with validation-based selection.

Every loss gets the same network, features, splits, hyperparameter grid, and selection
rule (updated_plan.tex: comparable tuning budgets). Epochs and hyperparameters are chosen
on the validation days by `select_by`:
  "own_loss"    : the loss's own validation loss (for QP regret this is minus the
                  validation realized utility)
  "val_utility" : the decision rule's validation realized utility, for every loss alike
The validation realized utility of the chosen model is recorded either way.
"""

import copy

import numpy as np
import torch

import losses
import metrics
import optim
from model import make_model

HPARAM_GRID = [{"lr": lr, "weight_decay": wd} for lr in (1e-3, 3e-3) for wd in (1e-5, 1e-3)]
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_DAYS = 32
SELECT_BY = "own_loss"
POWER_GRID = tuple(np.round(np.arange(0.25, 2.01, 0.25), 2))  # min-var dispersion gamma
CHUNK = 64  # days per forward pass at prediction time
EXPLODE = 10.0  # validation loss this many times its value at initialization = diverged


def _t(a):
    return torch.as_tensor(a, dtype=torch.float64)


def batch(data, days):
    """Features, target log variance, and eligibility for some days, as tensors."""
    return _t(data.features(days)), _t(data.target(days)), torch.as_tensor(data.mask[days])


def predict(model, data, days, chunk=CHUNK):
    """Forecast log variance (len(days), stocks)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(days), chunk):
            out.append(model(_t(data.features(days[i:i + chunk]))).numpy())
    return np.concatenate(out)


def _val_utility(model, data, rule, days):
    s = predict(model, data, days)
    return metrics.realized_utility(rule, np.exp(s / 2), np.exp(data.target(days) / 2),
                                    data.mask[days])


def _param_vector(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()


def _fit_one(data, loss_fn, val_loss_fn, rule_val, hp, init_seed, scale, train_days, val_days,
             max_epochs, patience, batch_days, select_by, model_name="mlp", optimizer="adamw"):
    torch.manual_seed(init_seed)
    model = make_model(model_name, data.lags, out_scale=scale[1], out_shift=scale[0]).double()
    theta0 = _param_vector(model)
    opt = optim.make_optimizer(optimizer, model, hp["lr"], hp["weight_decay"])
    gen = torch.Generator().manual_seed(init_seed)
    y_val, m_val = _t(data.target(val_days)), torch.as_tensor(data.mask[val_days])

    best = {"score": -np.inf}
    since_best = 0
    with torch.no_grad():  # a run whose validation loss passes EXPLODE x this has diverged
        val_loss0 = float(val_loss_fn(_t(predict(model, data, val_days)), y_val, m_val))
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(train_days), generator=gen).split(batch_days):
            x, y, m = batch(data, train_days[idx.numpy()])
            opt.zero_grad()
            loss_fn(model(x), y, m).backward()
            opt.step()
        model.eval()
        s_val = _t(predict(model, data, val_days))
        with torch.no_grad():
            val_loss = float(val_loss_fn(s_val, y_val, m_val))
        if not np.isfinite(val_loss) or val_loss > EXPLODE * abs(val_loss0):
            raise FloatingPointError(f"validation loss is {val_loss} at epoch {epoch}, "
                                     f"{val_loss0} at initialization ({hp})")
        if select_by == "own_loss":
            score = -val_loss
        else:
            score = _val_utility(model, data, rule_val, val_days)
        if score > best["score"]:
            best = {"score": score, "val_loss": val_loss, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    best["epochs_run"] = epoch
    model.load_state_dict(best.pop("state"))
    best["param_dist"] = float((_param_vector(model) - theta0).norm())  # distance traveled
    best["val_utility"] = _val_utility(model, data, rule_val, val_days)
    return model, best


def fit(data, loss_name, rule_train, rule_val, init_seed, train_days, val_days,
        select_by=SELECT_BY, grid=HPARAM_GRID, max_epochs=MAX_EPOCHS, patience=PATIENCE,
        batch_days=BATCH_DAYS, model_name="mlp", optimizer="adamw"):
    """Train over the hyperparameter grid; return the best model and a record of the search.

    A grid point whose validation loss becomes non-finite or exceeds EXPLODE times its
    value at initialization (a diverging step size) is recorded as diverged and skipped; FloatingPointError is raised only if all diverge.

    rule_train / rule_val are the decision rule as used on training / validation days (for
    minimum variance they carry different correlation matrices, and the validation loss
    uses the validation one). init_seed fixes the
    network initialization and minibatch order; use the same value for every loss so loss
    comparisons are paired.
    """
    y, m = data.target(train_days), data.mask[train_days]
    scale = (float(y[m].mean()), float(y[m].std()))
    # ListMLE / pairwise temperature: the typical cross-sectional spread of log variance
    temperature = float(np.nanmean(np.nanstd(np.where(m, y, np.nan), axis=-1)))
    loss_fn = losses.make_loss(loss_name, rule_train, temperature=temperature)
    val_loss_fn = losses.make_loss(loss_name, rule_val, temperature=temperature)
    results, diverged = [], []
    for hp in grid:
        try:
            model, rec = _fit_one(data, loss_fn, val_loss_fn, rule_val, hp, init_seed, scale,
                                  train_days, val_days, max_epochs, patience, batch_days,
                                  select_by, model_name, optimizer)
        except FloatingPointError as e:
            diverged.append({**hp, "error": str(e)})
            continue
        results.append((rec["score"], hp, rec, model))
    if not results:
        raise FloatingPointError(f"every grid point diverged: {diverged}")
    _, hp, rec, model = max(results, key=lambda t: t[0])
    info = {**hp, "model": model_name, "optimizer": optimizer, "select_by": select_by,
            "best_epoch": rec["epoch"], "epochs_run": rec["epochs_run"],
            "param_dist": rec["param_dist"],
            "val_utility": rec["val_utility"], "val_loss": rec["val_loss"],
            "out_shift": scale[0], "out_scale": scale[1], "temperature": temperature,
            "grid": [{**h, "val_utility": r["val_utility"], "val_loss": r["val_loss"],
                      "best_epoch": r["epoch"]} for _, h, r, _ in results],
            "diverged": diverged}
    return model, info


def calibrate_power(rule, sigma_hat_val, sigma_val, mask=None, grid=POWER_GRID):
    """Dispersion gamma maximizing validation realized utility of acting on sigma_hat^gamma
    (updated_plan.tex, min-var diagnostic; by P2 a common scale has no effect).
    Ties go to the gamma closest to 1 (on a log scale).
    """
    utils = [metrics.realized_utility(rule, sigma_hat_val ** g, sigma_val, mask) for g in grid]
    best = max(utils)
    return min((g for g, u in zip(grid, utils) if u == best), key=lambda g: abs(np.log(g)))
