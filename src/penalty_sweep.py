"""Stage 2 of the turnover-penalty experiment: model x loss x lambda x seed, trained.

    python src/penalty_sweep.py configs/turnover_penalty.json --workers 24 --threads 2

Each (model, optimizer, loss) cell keeps the learning rate and weight decay that the grid
named by "reuse_from" chose, so lambda is the only thing that varies within a cell. Every
run, lambda = 0 included, uses the "fit" settings of the config (consecutive-day batches,
selection by validation net Sharpe), so the lambda = 0 runs are the control.

The penalty scale of each loss (train.penalty_scale: validation loss of the OLS forecast
over its penalty) is computed once and saved to results/<name>/penalty_scale.json.
Results go to results/<name>/runs.jsonl; resumable like grid_sweep.

Run this on a compute node (slurm/penalty.sbatch).
"""

import grid_sweep  # noqa: I001  (first: sets the BLAS threads from --threads)

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path

import experiment
import numpy as np
import panel
import train
from run_sweep import RESULTS_DIR, parse_seeds

FIXED = grid_sweep.FIXED


def scales(cfg, path):
    """loss -> penalty scale, computed once and cached in `path`."""
    have = json.loads(path.read_text()) if path.exists() else {}
    if all(loss in have for loss in cfg["losses"]):
        return have
    data = panel.get(cfg["h"], cfg.get("pipeline", "ours"))
    rule = experiment.make_rules(cfg, data)
    tr, va = data.days("train"), data.days("val")
    import baselines
    ols = baselines.fit("ols", data, tr)
    for loss in cfg["losses"]:
        if loss not in have:
            have[loss] = train.penalty_scale(data, loss, rule["train"], rule["val"], tr, va,
                                             block=cfg["fit"].get("batch_days", 32), ols=ols)
            print(f"penalty scale {loss}: {have[loss]:.4g}", flush=True)
    path.write_text(json.dumps(have, indent=1))
    return have


def tasks(cfg, scale, forecast_dir):
    d = RESULTS_DIR / cfg["reuse_from"]
    chosen = grid_sweep.select(grid_sweep.read(d / "tune.jsonl"), grid_sweep.read(d / "seeds.jsonl"))
    fixed = {k: cfg[k] for k in FIXED if k in cfg}
    for (model, opt, loss), r in sorted(chosen.items()):
        if model not in cfg["models"] or opt not in cfg["optimizers"] or loss not in cfg["losses"]:
            continue
        for lam, seed in itertools.product(cfg["lambdas"], parse_seeds(cfg["seeds"])):
            yield {"seed": seed, "model": model, "optimizer": opt, "loss": loss,
                   "lr": cfg.get("lr", r["lr"]),  # "lr" in the config overrides the cell's
                   "weight_decay": r["weight_decay"], "turnover_lambda": lam,
                   "penalty_scale": scale[loss], **fixed, "forecast_dir": forecast_dir}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="run only the first N tasks (smoke test)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out_dir = RESULTS_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    # in a child process: torch's thread pool, once used, deadlocks the workers forked later
    with mp.Pool(1) as pool:
        scale = pool.apply(scales, (cfg, out_dir / "penalty_scale.json"))
    todo = list(tasks(cfg, scale, str(out_dir / "forecasts")))
    print(f"{len(todo)} tasks in the design", flush=True)
    if args.limit:
        todo = todo[:args.limit]
    out = out_dir / "runs.jsonl"
    grid_sweep.run_tasks(todo, out, args.workers, cfg.get("fit", {}))
    # a run that diverges at its cell's learning rate is refit at a third of it, at most
    # MAX_FALLBACKS times; the learning rate used is recorded with each run
    for _ in range(MAX_FALLBACKS):
        retry = fallbacks(todo, grid_sweep.read(out))
        if not retry:
            break
        grid_sweep.run_tasks(retry, out, args.workers, cfg.get("fit", {}))


MAX_FALLBACKS = 2
POINT = ("model", "optimizer", "loss", "turnover_lambda", "seed")


def fallbacks(todo, runs):
    """Tasks at a third of the smallest learning rate tried, for each design point with no
    finished run whose runs diverged, within MAX_FALLBACKS steps of the cell's rate."""
    ok = {tuple(r[k] for k in POINT) for r in runs if r.get("status", "ok") == "ok"}
    tried = {}
    for r in runs:
        p = tuple(r[k] for k in POINT)
        tried[p] = min(tried.get(p, np.inf), r["lr"])
    out = []
    for t in todo:
        p = tuple(t[k] for k in POINT)
        if p in ok or p not in tried or tried[p] < t["lr"] / 3 ** MAX_FALLBACKS * 1.01:
            continue
        out.append({**t, "lr": tried[p] / 3})
    return out


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
