"""One synthetic run: (seed, snr, T, rule, loss) -> a flat dict of settings and metrics.

    python src/experiment.py --seed 3 --snr 0.1 --T 240 --rule topk --loss dfl
"""

import argparse
import json
import time

import data
import metrics
import rules
import synthetic
import train


def init_seed(seed, T):
    """Network init / minibatch seed: shared by all losses and SNRs at a given (seed, T)."""
    return 1_000_003 * seed + T


def evaluate(rule, scores, mu, prefix):
    out = {}
    for name, value in {**metrics.decision_metrics(rule, scores, mu),
                        **metrics.prediction_metrics(scores, mu)}.items():
        out[f"{prefix}{name}"] = value
    if rule.name == "topk":
        for name, value in metrics.cutoff_metrics(scores, mu, rule.k).items():
            out[f"{prefix}{name}"] = value
    return out


def run_one(cfg, cal=None, parts=None, **fit_kwargs):
    """cfg: seed, snr, T, rule, loss, and optionally k, lam, rule_world ("linear")."""
    t0 = time.time()
    cal = cal if cal is not None else data.load_calibration()
    d = synthetic.get_dataset(cfg["seed"], cfg["snr"], cfg["T"], rule=cfg.get("world", "linear"),
                              cal=cal, parts=parts)
    rule = rules.make_rule(cfg["rule"], d["Sigma"], k=cfg.get("k", rules.K_DEFAULT),
                           lam=cfg.get("lam", rules.LAM_DEFAULT))
    model, info = train.fit(d, cfg["loss"], rule, init_seed(cfg["seed"], cfg["T"]), **fit_kwargs)

    s_train = train.predict(model, d["x_train"])
    s_val = train.predict(model, d["x_val"])
    s_test = train.predict(model, d["x_test"])
    out = {**cfg, "k": getattr(rule, "k", None), "lam": getattr(rule, "lam", None),
           **{k: v for k, v in info.items() if k != "grid"}, "grid": info["grid"]}
    out.update(evaluate(rule, s_test, d["mu_test"], "test_"))
    out.update(evaluate(rule, s_train, d["mu_train"], "train_"))
    if rule.name == "mvo":
        a = train.calibrate_scale(rule, s_val, d["r_val"])
        out["scale_a"] = a
        out.update(evaluate(rule, a * s_test, d["mu_test"], "test_cal_"))
    out["seconds"] = round(time.time() - t0, 2)
    out["git_commit"] = synthetic._git_commit()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snr", type=float, default=0.1)
    ap.add_argument("--T", type=int, default=240)
    ap.add_argument("--rule", default="topk", choices=["topk", "mvo"])
    ap.add_argument("--loss", default="mse", choices=["mse", "listmle", "dfl"])
    args = ap.parse_args()
    out = run_one(vars(args))
    print(json.dumps({k: v for k, v in out.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
