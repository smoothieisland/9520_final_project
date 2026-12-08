"""Main grid: model x optimizer x loss x seed on one decision rule (checkpoint.tex).

    python src/grid_sweep.py configs/grid.json --phase tune  --workers 12 --threads 4
    python src/grid_sweep.py configs/grid.json --phase seeds --workers 12 --threads 4
    python src/grid_sweep.py configs/grid.json --phase all   ...  (tune, then seeds)

tune : every (model, optimizer, loss, lr, weight_decay) at the first seed, plus the
       non-learned baselines -> results/<name>/tune.jsonl
seeds: for each (model, optimizer, loss) cell, the grid point with the lowest validation
       loss (the loss's own) is refit at the remaining seeds -> results/<name>/seeds.jsonl;
       a point that diverges at any seed is dropped and the next best is refit instead
The first seed's run of a cell is its chosen tuning run, so it is not refit. Both phases
skip tasks already in their output file, so a killed job resumes. Test forecasts of every
run are saved to results/<name>/forecasts/ (gitignored) for disagreement analysis.

Run this on a compute node (slurm/grid.sbatch), not the login node.
"""

import os
import sys


def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# BLAS / torch threads per worker; must be set before numpy and torch are imported
os.environ["VOL_THREADS"] = _arg("--threads", "4")
import threads  # noqa: E402,F401

import argparse
import itertools
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np

import experiment
from run_sweep import RESULTS_DIR, parse_seeds

CELL = ("model", "optimizer", "loss")
MAX_FALLBACKS = 20
TASK = ("seed", "model", "optimizer", "loss", "lr", "weight_decay", "turnover_lambda")
FIXED = ("pipeline", "h", "rule", "k", "train_stride", "val_stride", "train_eval_stride", "select_by", "cost_bps")


def key(run):
    return tuple(run.get(k) for k in TASK)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def tune_tasks(cfg, forecast_dir):
    """With "reuse_from": <name>, each cell is run only at the point that grid chose
    (no tuning), so the seeds phase refits that point."""
    seed = parse_seeds(cfg["seeds"])[0]
    fixed = {k: cfg[k] for k in FIXED if k in cfg}
    for b in cfg.get("baselines", []):
        yield {"seed": seed, "loss": b, **fixed, "forecast_dir": forecast_dir}
    if "reuse_from" in cfg:
        d = RESULTS_DIR / cfg["reuse_from"]
        for c, r in sorted(select(read(d / "tune.jsonl"), read(d / "seeds.jsonl")).items()):
            yield {"seed": seed, **dict(zip(CELL, c)), "lr": r["lr"],
                   "weight_decay": r["weight_decay"], **fixed, "forecast_dir": forecast_dir}
        return
    for model, opt, loss in itertools.product(cfg["models"], cfg["optimizers"], cfg["losses"]):
        for lr, wd in itertools.product(cfg["lr_grid"][opt], cfg["wd_grid"][opt]):
            yield {"seed": seed, "model": model, "optimizer": opt, "loss": loss, "lr": lr,
                   "weight_decay": wd, **fixed, "forecast_dir": forecast_dir}


def _point(r):
    return tuple(r[k] for k in CELL) + (r["lr"], r["weight_decay"])


def untrainable(tune, seeds):
    """(cell, seed) pairs that diverge even at the cell's smallest learning rate: there the
    initialization, not the step size, is at fault, so they do not rule out a grid point."""
    lowest = {}
    for r in tune:
        if "optimizer" in r:
            c = tuple(r[k] for k in CELL)
            lowest[c] = min(lowest.get(c, np.inf), r["lr"])
    return {(tuple(r[k] for k in CELL), r["seed"]) for r in seeds
            if r.get("status") == "diverged" and r["lr"] == lowest.get(tuple(r[k] for k in CELL))}


def select(tune, seeds=()):
    """(model, optimizer, loss) -> the finished tuning run with the lowest validation loss,
    among grid points that did not diverge on any other seed. A step size that trains at
    the first seed but diverges at another is unusable, so the cell falls back to its next
    best point (and its seeds are refit there). Divergence at an untrainable seed (see
    `untrainable`) does not count."""
    bad_seed = untrainable(tune, seeds)
    unstable = {_point(r) for r in seeds if r.get("status") == "diverged"
                and (tuple(r[k] for k in CELL), r["seed"]) not in bad_seed}
    best = {}
    for r in tune:
        if r.get("status", "ok") != "ok" or "optimizer" not in r or _point(r) in unstable:
            continue
        c = tuple(r[k] for k in CELL)
        if np.isfinite(r["val_loss"]) and (c not in best or r["val_loss"] < best[c]["val_loss"]):
            best[c] = r
    return best


def seed_tasks(cfg, tune, forecast_dir, seeds=()):
    fixed = {k: cfg[k] for k in FIXED if k in cfg}
    bad_seed = untrainable(tune, seeds)
    for c, r in sorted(select(tune, seeds).items()):
        for seed in parse_seeds(cfg["seeds"])[1:]:
            if (c, seed) in bad_seed:
                continue
            yield {"seed": seed, **dict(zip(CELL, c)), "lr": r["lr"],
                   "weight_decay": r["weight_decay"], **fixed, "forecast_dir": forecast_dir}


def _work(args):
    run, fit_kwargs = args
    try:
        return experiment.run_one(run, **fit_kwargs)
    except FloatingPointError as e:
        return {**run, "status": "diverged", "error": str(e)}
    except Exception:  # noqa: BLE001  record and move on; one bad task must not stop the grid
        return {**run, "status": "error", "error": traceback.format_exc(limit=5)}


def _pin_gpu(counter, devices):
    """Pool initializer: give each worker one of the job's GPUs, round robin, before CUDA
    starts in it (the parent never initializes CUDA, so forking is safe)."""
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[i % len(devices)]


def run_tasks(tasks, out, workers, fit_kwargs, gpus=False):
    done = {key(r) for r in read(out)}
    # longest first (pairwise loss, then the MLP) so the pool does not end on a straggler
    todo = sorted((t for t in tasks if key(t) not in done),
                  key=lambda t: (t["loss"] != "pairwise", t.get("model") != "mlp"))
    print(f"{out.name}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    t0 = time.time()
    pool_kw = {"maxtasksperchild": 20}
    if gpus:  # workers stay alive so the round robin keeps one worker set per GPU
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if devices == [""]:
            raise RuntimeError("--gpus needs CUDA_VISIBLE_DEVICES (set by Slurm's --gres=gpu)")
        pool_kw = {"initializer": _pin_gpu, "initargs": (mp.Value("i", 0), devices)}
    with mp.Pool(workers, **pool_kw) as pool, out.open("a") as f:
        for i, res in enumerate(pool.imap_unordered(_work, [(t, fit_kwargs) for t in todo]), 1):
            res.pop("grid", None)
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} {res.get('model', '-')} {res.get('optimizer', '-')} "
                  f"{res['loss']} lr={res.get('lr')} lam={res.get('turnover_lambda')} seed={res['seed']} "
                  f"{res.get('status', 'ok')} {res.get('seconds', '')}s, {time.time() - t0:.0f}s",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--phase", choices=["tune", "seeds", "all"], default="all")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpus", action="store_true",
                    help="spread workers over the GPUs in CUDA_VISIBLE_DEVICES")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out_dir = RESULTS_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    forecast_dir = str(out_dir / "forecasts")
    fit_kwargs = cfg.get("fit", {})
    if args.phase in ("tune", "all"):
        run_tasks(list(tune_tasks(cfg, forecast_dir)), out_dir / "tune.jsonl", args.workers,
                  fit_kwargs, args.gpus)
    if args.phase in ("seeds", "all"):
        tune, out = read(out_dir / "tune.jsonl"), out_dir / "seeds.jsonl"
        for _ in range(MAX_FALLBACKS + 1):  # refit until every chosen point trains at every seed
            n = len(read(out))
            run_tasks(list(seed_tasks(cfg, tune, forecast_dir, read(out))), out, args.workers,
                      fit_kwargs, args.gpus)
            if len(read(out)) == n:
                break


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
