"""Run a grid of experiments from a config file.

    python src/run_sweep.py configs/smoke.json
    python src/run_sweep.py configs/core.json --workers 3

Appends one JSON line per run to results/<name>/runs.jsonl. Runs already in that file are
skipped, so an interrupted sweep resumes where it stopped. Baselines are deterministic, so
they run for the first seed only. Each worker holds about 0.5 GB of panel data per
horizon; runs are ordered horizon-major so workers rarely rebuild it. The node slice has
4 CPUs and 10 GB, so keep --workers at 3 or fewer.
"""

import os
import sys

# one BLAS thread per worker, at most 4 in all (the slice's CPU quota); must precede numpy
_workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
os.environ.setdefault("VOL_THREADS", str(max(1, 4 // _workers)))
import threads  # noqa: E402,F401

import argparse
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import baselines
import experiment
import rules

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
KEY = ("seed", "h", "rule", "k", "loss", "train_frac")
FIXED = ("train_stride", "val_stride", "train_eval_stride", "shrink", "select_by", "cost_bps")


def parse_seeds(s):
    """'0-4' -> [0, 1, 2, 3, 4]; '0,3,7' -> [0, 3, 7]."""
    out = []
    for part in str(s).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def grid(cfg):
    seeds = parse_seeds(cfg["seeds"])
    fixed = {k: cfg[k] for k in FIXED if k in cfg}
    for h, rule, frac, loss, seed in itertools.product(
            cfg["h"], cfg["rules"], cfg.get("train_frac", [1.0]), cfg["losses"], seeds):
        if loss in baselines.BASELINES and seed != seeds[0]:
            continue
        ks = cfg.get("k", [rules.K_DEFAULT]) if rule == "bottomk" else [None]
        for k in ks:
            run = {"seed": seed, "h": h, "rule": rule, "loss": loss, "train_frac": frac, **fixed}
            if k is not None:
                run["k"] = k
            yield run


def key(run):
    return tuple(run.get(k) for k in KEY)


def _work(args):
    run, fit_kwargs = args
    return experiment.run_one(run, **fit_kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out_dir = RESULTS_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    out = out_dir / "runs.jsonl"

    done = set()
    if out.exists():
        done = {key(json.loads(line)) for line in out.read_text().splitlines() if line}
    todo = [r for r in grid(cfg) if key(r) not in done]
    print(f"{len(done)} runs done, {len(todo)} to go")

    fit_kwargs = cfg.get("fit", {})
    t0 = time.time()
    with mp.Pool(args.workers) as pool, out.open("a") as f:
        for i, res in enumerate(pool.imap(_work, [(r, fit_kwargs) for r in todo]), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} runs ({res['rule']} {res['loss']} h={res['h']} "
                  f"seed={res['seed']}), {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
