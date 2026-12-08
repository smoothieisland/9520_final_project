"""One run: (seed, h, rule, k, loss, train_frac) -> a flat dict of settings and metrics.

    python src/experiment.py --rule bottomk --loss mse --h 21
    python src/experiment.py --rule minvar --loss trailing --h 21

`loss` is a training loss (mse, qlike, pairwise, listmle, dfl) or a non-learned baseline (trailing, har,
ols; see baselines.py). Test metrics are computed on every test decision day; the
backtest rebalances every h days. Train metrics (for train-test gaps) use every
`train_eval_stride`-th training day to keep min-var solves cheap.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import baselines
import metrics
import panel
import rules
import train

LOSSES = ("mse", "qlike", "pairwise", "listmle", "dfl")
FORECAST_KEY = ("seed", "h", "rule", "k", "loss", "model", "optimizer", "lr", "weight_decay",
                "turnover_lambda")
COST_BPS = 10.0  # assumed one-way trading cost for net returns, labeled as such
_R = {}


def init_seed(seed, h, train_frac):
    """Network init / minibatch seed: shared by every loss and rule at (seed, h, train_frac),
    so loss comparisons are paired."""
    return 1_000_003 * seed + 1009 * h + int(round(1000 * train_frac))


def make_rules(cfg, data):
    """The rule on each split: min-var carries that split's correlation matrix."""
    if cfg["rule"] == "bottomk":
        r = rules.BottomK(cfg.get("k", rules.K_DEFAULT))
        return {s: r for s in panel.SPLITS}
    shrink = cfg.get("shrink", 0.5)
    out = {}
    for s in panel.SPLITS:
        key = (data.h, s, shrink)  # depends on the split bounds only, but cheap to key by h
        if key not in _R:
            _R[key] = data.correlation(s, shrink=shrink)[0]
        out[s] = rules.MinVar(_R[key])
    return out


def evaluate(rule, data, s_hat, days, prefix, prediction=True, backtest=True, cost_bps=COST_BPS):
    """Metrics of forecasts s_hat (log variance) on decision days, keys prefixed."""
    y, m = data.target(days), data.mask[days]
    sigma, sigma_hat = np.exp(y / 2), np.exp(s_hat / 2)
    out = dict(metrics.decision_metrics(rule, sigma_hat, sigma, m))
    if prediction:
        out.update(metrics.prediction_metrics(s_hat, y, m))
    if prediction and rule.name == "bottomk":
        out.update(metrics.cutoff_metrics(s_hat, y, rule.k, m))
    if backtest:
        reb = np.arange(0, len(days), data.h)
        w = rule.weights(sigma_hat[reb], m[reb])
        ret = data.ret[days[reb][:, None] + np.arange(1, data.h + 1)].reshape(-1, w.shape[1])
        gross, _ = metrics.backtest(w, ret, data.h)
        net, _ = metrics.backtest(w, ret, data.h, cost=cost_bps / 1e4)
        out.update(gross)
        out["net_ann_return"] = net["ann_return"]
        if data.h == 1:  # the paper's bottom-quintile portfolio, for comparison with its numbers
            q1 = metrics.quintile_portfolio(sigma_hat, data.ret[days + 1], m)
            out.update({f"paper_q1_{k}": v for k, v in q1.items()})
    return {f"{prefix}{k}": v for k, v in out.items()}


def git_commit():
    """HEAD commit, suffixed '-dirty' if src/ has uncommitted changes (None outside git)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    try:
        dirty = git("status", "--porcelain", "--", ".")
        return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def affine_calibration(s_val, y_val, m_val):
    """(a, b) of the pooled least-squares fit y ~ a + b s on validation stocks and days.

    Applied to test forecasts before NMSE so that losses which do not learn the level or
    scale of log variance (pairwise, SPO+) are scored on what they do learn. For b > 0 it
    leaves every bottom-k portfolio unchanged (P1).
    """
    s, y = s_val[m_val], y_val[m_val]
    b = np.cov(s, y)[0, 1] / s.var(ddof=1)
    return float(y.mean() - b * s.mean()), float(b)


def run_one(cfg, **fit_kwargs):
    """cfg: seed, h, rule, loss, and optionally pipeline (panel.PIPELINES), k, train_frac, train_stride, val_stride,
    train_eval_stride, shrink, select_by, cost_bps, turnover_lambda, penalty_scale, model, optimizer, lr and weight_decay
    (a single grid point), forecast_dir (save the test forecasts there as float32 .npy), impulse_dir
    (save the trained model's impulse responses and weights there; impulse.py)."""
    t0 = time.time()
    data = panel.get(cfg["h"], cfg.get("pipeline", "ours"))
    frac = cfg.get("train_frac", 1.0)
    train_days = data.days("train", frac, cfg.get("train_stride", 1))
    val_days = data.days("val", stride=cfg.get("val_stride", 1))
    test_days = data.days("test")
    rule = make_rules(cfg, data)

    out = {**cfg, "k": getattr(rule["test"], "k", None), "n_train_days": len(train_days)}
    if cfg["loss"] in baselines.BASELINES:
        predictor = baselines.fit(cfg["loss"], data, train_days)
        predict = lambda days: predictor(data, days)  # noqa: E731
    else:
        if "select_by" in cfg:
            fit_kwargs["select_by"] = cfg["select_by"]
        for k in ("turnover_lambda", "penalty_scale"):
            if k in cfg:
                fit_kwargs[k] = cfg[k]
        fit_kwargs["cost_bps"] = cfg.get("cost_bps", COST_BPS)
        for k in ("model", "optimizer"):
            if k in cfg:
                fit_kwargs[f"{k}_name" if k == "model" else k] = cfg[k]
        if "lr" in cfg:
            fit_kwargs["grid"] = [{"lr": cfg["lr"], "weight_decay": cfg.get("weight_decay", 0.0)}]
        model, info = train.fit(data, cfg["loss"], rule["train"], rule["val"],
                                init_seed(cfg["seed"], cfg["h"], frac), train_days, val_days,
                                **fit_kwargs)
        predict = lambda days: train.predict(model, data, days)  # noqa: E731
        out.update({k: v for k, v in info.items() if k != "grid"}, grid=info["grid"])

    cost = cfg.get("cost_bps", COST_BPS)
    s_test = predict(test_days)
    out.update(evaluate(rule["test"], data, s_test, test_days, "test_", cost_bps=cost))
    s_val = predict(val_days)
    a, b = affine_calibration(s_val, data.target(val_days), data.mask[val_days])
    m_test = data.mask[test_days]
    out.update(cal_a=a, cal_b=b,
               test_nmse_cal=metrics.nmse(a + b * s_test, data.target(test_days), m_test),
               test_qlike_cal=metrics.qlike(a + b * s_test, data.target(test_days), m_test),
               val_nmse=metrics.nmse(s_val, data.target(val_days), data.mask[val_days]))
    name = "_".join(f"{k}={cfg[k]}" for k in sorted(cfg) if k in FORECAST_KEY)
    if cfg.get("forecast_dir"):
        d = Path(cfg["forecast_dir"])
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{name}.npy", np.where(m_test, s_test, np.nan).astype(np.float32))
        out["forecast_file"] = f"{name}.npy"
    if cfg.get("impulse_dir") and cfg["loss"] not in baselines.BASELINES:
        import impulse  # impulse responses and weights of the trained model (impulse_refit.py)
        out["impulse_file"] = impulse.save(model, data, test_days, cfg["impulse_dir"], name)
    train_eval = data.days("train", frac, cfg.get("train_eval_stride", 5))
    out.update(evaluate(rule["train"], data, predict(train_eval), train_eval, "train_",
                        backtest=False))
    if cfg["rule"] == "minvar":
        s_val, m_val = predict(val_days), data.mask[val_days]
        g = train.calibrate_power(rule["val"], np.exp(s_val / 2),
                                  np.exp(data.target(val_days) / 2), m_val)
        out["gamma"] = float(g)
        out.update(evaluate(rule["test"], data, g * s_test, test_days, "test_cal_",
                            prediction=False, cost_bps=cost))
    out["seconds"] = round(time.time() - t0, 2)
    out["git_commit"] = git_commit()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h", type=int, default=21)
    ap.add_argument("--rule", default="bottomk", choices=["bottomk", "minvar"])
    ap.add_argument("--k", type=int, default=rules.K_DEFAULT)
    ap.add_argument("--loss", default="mse", choices=[*LOSSES, *baselines.BASELINES])
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--train_stride", type=int, default=1)
    ap.add_argument("--val_stride", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=train.MAX_EPOCHS)
    args = vars(ap.parse_args())
    out = run_one(args, max_epochs=args.pop("max_epochs"))
    print(json.dumps({k: v for k, v in out.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
