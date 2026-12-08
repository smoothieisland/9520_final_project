"""Training: fit one model for one (panel, loss, rule), with validation-based selection.

Every loss gets the same network, features, splits, hyperparameter grid, and selection
rule (updated_plan.tex: comparable tuning budgets). Epochs and hyperparameters are chosen
on the validation days by `select_by`:
  "own_loss"    : the loss's own validation loss (for QP regret this is minus the
                  validation realized utility)
  "val_utility" : the decision rule's validation realized utility, for every loss alike
  "val_net_sharpe": validation Sharpe ratio net of cost_bps (net annual return over gross
                  volatility), for every loss alike
The validation realized utility of the chosen model is recorded either way.

With turnover_lambda > 0, training adds turnover_lambda * penalty_scale * the turnover
penalty (losses.turnover_penalty) on each batch; block_batches makes each batch a run of
consecutive days, which the penalty needs. penalty_scale(...) gives the scale that makes
lambda = 1 mean "for the OLS forecast, the penalty equals the loss".
"""

import copy

import numpy as np
import torch

import losses
import metrics
import optim
from model import SEQUENCE, make_model

HPARAM_GRID = [{"lr": lr, "weight_decay": wd} for lr in (1e-3, 3e-3) for wd in (1e-5, 1e-3)]
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_DAYS = 32
SELECT_BY = "own_loss"
POWER_GRID = tuple(np.round(np.arange(0.25, 2.01, 0.25), 2))  # min-var dispersion gamma
CHUNK = 64  # days per forward pass at prediction time
EXPLODE = 10.0  # validation loss this many times its value at initialization = diverged


def placement(model_name):
    """(device, dtype) for a model: the sequence models train in float32, on a GPU if one is
    visible; the linear model and the MLP stay in float64 on the CPU, as in the main grid."""
    if model_name in SEQUENCE:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float32
    return torch.device("cpu"), torch.float64


def _t(a, dtype=torch.float64, device="cpu"):
    return torch.as_tensor(a, dtype=dtype, device=device)


def batch(data, days, dtype=torch.float64, device="cpu"):
    """Features, target log variance, and eligibility for some days, as tensors."""
    return (_t(data.features(days), dtype, device), _t(data.target(days), dtype, device),
            torch.as_tensor(data.mask[days], device=device))


def predict(model, data, days, chunk=None):
    """Forecast log variance (len(days), stocks), as float64 on the CPU."""
    chunk = chunk or getattr(model, "predict_days", CHUNK)
    p = next(model.parameters())
    out = []
    with torch.no_grad():
        for i in range(0, len(days), chunk):
            d = days[i:i + chunk]
            x = _t(data.features(d), p.dtype, p.device)
            m = torch.as_tensor(data.mask[d], device=p.device)
            out.append(model(x, m).cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def _batches(n, batch_days, gen, blocks):
    """Index batches for one epoch: a random partition (default) or, with blocks, runs of
    batch_days consecutive positions from a random offset, in random order (runs shorter
    than 2 days, which have no day pairs, are dropped)."""
    if not blocks:
        return torch.randperm(n, generator=gen).split(batch_days)
    off = int(torch.randint(batch_days, (1,), generator=gen))
    edges = sorted({0, n, *range(off, n, batch_days)})
    runs = [torch.arange(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]
    return [runs[i] for i in torch.randperm(len(runs), generator=gen)]


def net_sharpe(rule, data, s, days, cost_bps):
    """Sharpe ratio of the rule's portfolio on forecasts s, net of cost_bps per unit of
    one-way turnover: net annual return over gross volatility, as in experiment.evaluate."""
    reb = np.arange(0, len(days), data.h)
    w = rule.weights(np.exp(s[reb] / 2), data.mask[days][reb])
    ret = data.ret[days[reb][:, None] + np.arange(1, data.h + 1)].reshape(-1, w.shape[1])
    gross, _ = metrics.backtest(w, ret, data.h)
    net, _ = metrics.backtest(w, ret, data.h, cost=cost_bps / 1e4)
    return net["ann_return"] / gross["ann_vol"]


def penalty_scale(data, loss_name, rule_train, rule_val, train_days, val_days, block=32,
                  ols=None):
    """Validation loss of the OLS forecast over its turnover penalty, both averaged over
    runs of `block` consecutive validation days (the batches training sees). Pass a fitted
    OLS predictor as `ols` to reuse it across losses."""
    if ols is None:
        import baselines
        ols = baselines.fit("ols", data, train_days)
    y, m = data.target(train_days), data.mask[train_days]
    temperature = float(np.nanmean(np.nanstd(np.where(m, y, np.nan), axis=-1)))
    loss_fn = losses.make_loss(loss_name, rule_val, temperature=temperature)
    base, pen = [], []
    for i in range(0, len(val_days) - 1, block):
        d = val_days[i:i + block]
        s = _t(ols(data, d))
        y, m = _t(data.target(d)), torch.as_tensor(data.mask[d])
        with torch.no_grad():
            base.append(float(loss_fn(s, y, m)))
            pen.append(float(losses.turnover_penalty(s, m)))
    return float(np.mean(base) / np.mean(pen))


def _val_utility(model, data, rule, days):
    s = predict(model, data, days)
    return metrics.realized_utility(rule, np.exp(s / 2), np.exp(data.target(days) / 2),
                                    data.mask[days])


def _param_vector(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()


def _fit_one(data, loss_fn, val_loss_fn, rule_val, hp, init_seed, scale, train_days, val_days,
             max_epochs, patience, batch_days, select_by, model_name="mlp", optimizer="adamw",
             turnover_lambda=0.0, penalty_scale=1.0, block_batches=False, cost_bps=10.0):
    torch.manual_seed(init_seed)
    device, dtype = placement(model_name)
    model = make_model(model_name, data.lags, out_scale=scale[1], out_shift=scale[0])
    model = model.to(device=device, dtype=dtype)
    theta0 = _param_vector(model)
    opt = optim.make_optimizer(optimizer, model, hp["lr"], hp["weight_decay"])
    gen = torch.Generator().manual_seed(init_seed)
    y_val = _t(data.target(val_days), dtype, device)
    m_val = torch.as_tensor(data.mask[val_days], device=device)

    best = {"score": -np.inf}
    since_best = 0
    with torch.no_grad():  # a run whose validation loss passes EXPLODE x this has diverged
        val_loss0 = float(val_loss_fn(_t(predict(model, data, val_days), dtype, device), y_val, m_val))
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in _batches(len(train_days), batch_days, gen, block_batches):
            x, y, m = batch(data, train_days[idx.numpy()], dtype, device)
            opt.zero_grad()
            s = model(x, m)
            loss = loss_fn(s, y, m)
            if turnover_lambda:
                loss = loss + turnover_lambda * penalty_scale * losses.turnover_penalty(s, m)
            loss.backward()
            opt.step()
        model.eval()
        s_val = _t(predict(model, data, val_days), dtype, device)
        with torch.no_grad():
            val_loss = float(val_loss_fn(s_val, y_val, m_val))
        if not np.isfinite(val_loss) or val_loss > EXPLODE * abs(val_loss0):
            raise FloatingPointError(f"validation loss is {val_loss} at epoch {epoch}, "
                                     f"{val_loss0} at initialization ({hp})")
        if select_by == "own_loss":
            score = -val_loss
        elif select_by == "val_net_sharpe":
            score = net_sharpe(rule_val, data, s_val.cpu().numpy().astype(np.float64), val_days,
                               cost_bps)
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
        batch_days=BATCH_DAYS, model_name="mlp", optimizer="adamw", turnover_lambda=0.0,
        penalty_scale=1.0, block_batches=False, cost_bps=10.0):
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
                                  select_by, model_name, optimizer, turnover_lambda,
                                  penalty_scale, block_batches, cost_bps)
        except FloatingPointError as e:
            diverged.append({**hp, "error": str(e)})
            continue
        results.append((rec["score"], hp, rec, model))
    if not results:
        raise FloatingPointError(f"every grid point diverged: {diverged}")
    _, hp, rec, model = max(results, key=lambda t: t[0])
    info = {**hp, "model": model_name, "optimizer": optimizer, "select_by": select_by,
            "turnover_lambda": turnover_lambda, "penalty_scale": penalty_scale,
            "block_batches": block_batches, "val_score": rec["score"],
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
