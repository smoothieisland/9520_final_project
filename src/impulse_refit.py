"""Impulse-response surfaces for the main grid's linear and MLP cells (impulse.py).

    python src/impulse_refit.py --workers 16 --threads 2      # on a compute node (slurm/impulse.sbatch)
    python src/impulse_refit.py --phase refit --model lstm --workers 5 --threads 8
    python src/impulse_refit.py --phase report                # after: do the refits reproduce?

refit  : no weights were saved, so cells are refit with their recorded settings and
         impulse_dir set, at the seed with the median validation loss (as in the paper) and,
         for a seed-to-seed noise floor, the next one up. MLP: every cell, both seeds; float64
         on the CPU, so a refit reproduces its recorded run. CNN and LSTM (trained on GPUs,
         refit on CPUs here, so a refit is a new draw from its cell, not a copy): AdamW only,
         the second seed for MSE only.
linear : no refit. A linear model's forecast is exactly c + beta . x, so beta is recovered
         from its saved test forecasts by least squares on the test features (every seed of
         every cell), and R(k, delta) = c + beta_k delta, realistic = beta_today delta.
Writes results/impulse/{runs_<model>.jsonl, linear.jsonl, surfaces/*.npz, forecasts/}.
"""

import grid_sweep  # noqa: I001  (first: sets the BLAS threads from --threads)

import argparse
import json
import multiprocessing as mp

import numpy as np

import impulse
from grid_analysis import load
from run_sweep import RESULTS_DIR

GRIDS = {"linear": "grid_paper_fixed", "mlp": "grid_paper_fixed", "cnn": "grid_paper_seq_cnn",
         "lstm": "grid_paper_seq_lstm"}
SCOPE = {"mlp": (None, None), "cnn": (("adamw",), ("mse",)), "lstm": (("adamw",), ("mse",))}  # optimizers, second-seed losses
OUT = RESULTS_DIR / "impulse"
SURF = OUT / "surfaces"
EXCLUDE = {("linear", "sgd", "qlike")}
COMPARE = ("test_nmse_cal", "test_rank_corr", "test_turnover", "test_net_ann_return", "val_loss")


def final_runs(model):
    runs = load(GRIDS[model])[0]
    runs = runs[runs["model"] == model]
    return runs[[c not in EXCLUDE for c in zip(runs.model, runs.optimizer, runs.loss)]]


def refit_tasks(model):
    cfg = json.loads((RESULTS_DIR / GRIDS[model] / "config.json").read_text())
    fixed = {k: cfg[k] for k in grid_sweep.FIXED if k in cfg}
    optimizers, second = SCOPE[model]
    for (opt, loss), g in final_runs(model).groupby(["optimizer", "loss"]):
        if optimizers and opt not in optimizers:
            continue
        g = g.sort_values("val_loss").reset_index(drop=True)
        mid = len(g) // 2
        picks = [(mid, "median")]
        if second is None or loss in second:
            picks.append((min(mid + 1, len(g) - 1), "second"))
        for i, role in picks:
            r = g.loc[i]
            yield {"seed": int(r.seed), "model": model, "optimizer": opt, "loss": loss,
                   "lr": float(r.lr), "weight_decay": float(r.weight_decay), **fixed,
                   "forecast_dir": str(OUT / "forecasts"), "impulse_dir": str(SURF), "role": role}


def linear_surfaces():
    """Recover every linear run's coefficients from its saved test forecasts."""
    import panel
    runs = final_runs("linear")
    data = panel.get(1, "paper")
    days = data.days("test")
    m = data.mask[days]
    X = data.features(days)[m]
    A = np.hstack([np.ones((len(X), 1)), X])
    G = np.linalg.cholesky(A.T @ A)
    SURF.mkdir(parents=True, exist_ok=True)
    with (OUT / "linear.jsonl").open("w") as f:
        for r in runs.itertuples():
            y = np.load(RESULTS_DIR / GRIDS["linear"] / "forecasts" / r.forecast_file)[m].astype(np.float64)
            coef = np.linalg.solve(G.T, np.linalg.solve(G, A.T @ y))
            resid = np.abs(A @ coef - y).max()
            c, beta = coef[0], coef[1:]
            name = r.forecast_file.removesuffix(".npy")
            np.savez(SURF / f"{name}.npz", deltas=impulse.DELTAS,
                     surface=c + impulse.DELTAS[:, None] * beta[None, :],
                     real_deltas=impulse.REAL_DELTAS, realistic=beta[-1] * impulse.REAL_DELTAS, coef=coef)
            f.write(json.dumps({"model": "linear", "optimizer": r.optimizer, "loss": r.loss,
                                "seed": int(r.seed), "cal_a": r.cal_a, "cal_b": r.cal_b,
                                "test_turnover": r.test_turnover, "impulse_file": f"{name}.npz",
                                "max_abs_resid": float(resid)}) + "\n")
            print(f"linear {r.optimizer} {r.loss} seed {r.seed}: max |residual| {resid:.2e}", flush=True)


def report():
    import pandas as pd
    for model in SCOPE:
        new = pd.DataFrame(grid_sweep.read(OUT / f"runs_{model}.jsonl"))
        if not len(new):
            continue
        old = final_runs(model)
        keys = ["optimizer", "loss", "seed"]
        j = new.merge(old[keys + list(COMPARE)], on=keys, suffixes=("", "_recorded"))
        status = new["status"].value_counts().to_dict() if "status" in new else {}
        print(f"{model}: {len(new)} refits, {len(j)} matched to recorded runs; status {status}")
        for c in COMPARE:
            d = (j[c] - j[f"{c}_recorded"]).abs()
            sd = old.groupby(["optimizer", "loss"])[c].std().mean()
            print(f"  {c:22s} max |refit - recorded| {d.max():.2e} (mean seed s.d. in a cell {sd:.2e})")
    lin = pd.DataFrame(grid_sweep.read(OUT / "linear.jsonl"))
    if len(lin):
        print(f"{len(lin)} linear runs recovered; max |residual| {lin.max_abs_resid.max():.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "refit", "linear", "report"], default="all")
    ap.add_argument("--model", choices=list(SCOPE), default="mlp", help="the model to refit")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "refit"):
        cfg = json.loads((RESULTS_DIR / GRIDS[args.model] / "config.json").read_text())
        tasks = list(refit_tasks(args.model))
        print(f"{len(tasks)} {args.model} refits", flush=True)
        grid_sweep.run_tasks(tasks, OUT / f"runs_{args.model}.jsonl", args.workers, cfg.get("fit", {}))
    if args.phase in ("all", "linear"):
        linear_surfaces()
    if args.phase in ("all", "report"):
        report()


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
