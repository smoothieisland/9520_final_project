"""Run a grid of synthetic experiments from a config file.

    python src/run_sweep.py configs/pilot.json --workers 2

Appends one JSON line per run to results/<name>/runs.jsonl. Runs already in that file are
skipped, so an interrupted sweep resumes where it stopped.
"""

import argparse
import functools
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch

import data
import experiment
import synthetic
from make_synthetic import parse_seeds

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
KEY = ("seed", "snr", "T", "rule", "loss")


def grid(cfg):
    fixed = {k: cfg[k] for k in ("k", "lam", "world") if k in cfg}
    for seed, snr, T, rule, loss in itertools.product(
            parse_seeds(cfg["seeds"]), cfg["snr"], cfg["T"], cfg["rules"], cfg["losses"]):
        yield {"seed": seed, "snr": snr, "T": T, "rule": rule, "loss": loss, **fixed}


def key(run):
    return tuple(run[k] for k in KEY)


@functools.lru_cache(maxsize=None)
def _calibration():
    return data.load_calibration()


@functools.lru_cache(maxsize=4)
def _parts(seed, world):
    return synthetic.load_seed(seed, world)


def _work(run):
    torch.set_num_threads(1)
    return experiment.run_one(run, _calibration(), _parts(run["seed"], run.get("world", "linear")))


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
    # Seed-major order, so each worker reuses its loaded seed file.
    todo = [r for r in grid(cfg) if key(r) not in done]
    print(f"{len(done)} runs done, {len(todo)} to go")

    t0 = time.time()
    with mp.Pool(args.workers) as pool, out.open("a") as f:
        for i, res in enumerate(pool.imap_unordered(_work, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} runs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
