"""Top-k experiment: MSE vs top-k ListMLE on synthetic data.

    python src/make_synthetic.py --seeds 0-2 --rule linear   # once, writes seed files
    python src/run_topk.py --seeds 0-2 --snrs 0.02,0.1 --k 5

For each (loss, SNR, seed): tune over a small fixed grid (same grid for both losses),
selecting by that loss's own validation loss on realized returns, then evaluate on the
test months against the true mu. Writes one CSV row per (seed, loss, SNR) with the
settings used, and prints mean and std over seeds.

Test MSE is against mu: the test split stores no realized returns. Since the noise is
independent of x with mean zero, MSE against r would only add a constant.
"""

import argparse
import csv
import itertools
import time
from functools import partial
from pathlib import Path

import numpy as np

import data
import synthetic
import topk
from make_synthetic import parse_seeds

GRID = {"lr": [1e-3, 3e-3], "weight_decay": [0.0, 1e-3]}  # same budget for every loss
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results" / "topk_runs.csv"


def run_one(loss_name, d, k, seed):
    """Tune, train, and evaluate one loss on one dataset. Returns the chosen settings
    and test metrics."""
    loss_fn = topk.mse_loss if loss_name == "MSE" else partial(topk.listmle_loss, k=k)
    x_tr, r_tr = topk.to_torch(d["x_train"]), topk.to_torch(d["r_train"])
    x_va, r_va = topk.to_torch(d["x_val"]), topk.to_torch(d["r_val"])

    best = None
    for lr, wd in itertools.product(GRID["lr"], GRID["weight_decay"]):
        model, val = topk.train(loss_fn, x_tr, r_tr, x_va, r_va, seed, lr=lr, weight_decay=wd)
        if best is None or val < best["val_loss"]:
            best = {"model": model, "val_loss": val, "lr": lr, "weight_decay": wd}

    scores = topk.to_numpy(best["model"](topk.to_torch(d["x_test"])))
    mu = d["mu_test"]
    return {
        "lr": best["lr"],
        "weight_decay": best["weight_decay"],
        "val_loss": best["val_loss"],                                       # selection criterion
        "test_mse": float(((scores - mu) ** 2).mean()) * 1e4,               # squared percent
        "rank_corr": topk.rank_corr(scores, mu),
        "regret_bps": float(topk.topk_regret(scores, mu, k).mean()) * 1e4,  # monthly bps
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--snrs", default="0.02,0.1")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--T", type=int, default=synthetic.T_TRAIN_MAX, help="train+val months")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="per-run CSV")
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    snrs = [float(s) for s in args.snrs.split(",")]
    cal = data.load_calibration()
    n_train, n_val = synthetic.split_sizes(args.T)

    # Settings shared by every row, so each row stands on its own.
    settings = {
        "k": args.k, "T": args.T, "n_train": n_train, "n_val": n_val, "rule": "linear",
        "grid_lr": " ".join(map(str, GRID["lr"])),
        "grid_weight_decay": " ".join(map(str, GRID["weight_decay"])),
    }

    rows = []
    for seed in seeds:
        parts = synthetic.load_seed(seed)
        for snr in snrs:
            d = synthetic.get_dataset(seed, snr, args.T, cal=cal, parts=parts)
            for loss_name in ("MSE", "ListMLE"):
                t0 = time.time()
                m = run_one(loss_name, d, args.k, seed)
                secs = time.time() - t0
                rows.append({"seed": seed, "loss": loss_name, "snr": snr, **settings, **m,
                             "seconds": round(secs, 1)})
                print(f"seed {seed}  SNR {snr:<5}  {loss_name:<7}  regret {m['regret_bps']:6.2f} bps  "
                      f"rank corr {m['rank_corr']:.3f}  lr {m['lr']}  wd {m['weight_decay']}  "
                      f"({secs:.0f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}")

    print(f"\nk = {args.k}, T = {args.T}, {len(seeds)} seeds; mean (std) over seeds")
    print("test MSE is vs. true mu, in squared percent; regret in monthly bps\n")
    print(f"{'loss':<8} {'SNR':>6}  {'test MSE':>16}  {'rank corr':>15}  {'top-k regret':>15}")
    for snr in snrs:
        for loss_name in ("MSE", "ListMLE"):
            rs = [r for r in rows if r["loss"] == loss_name and r["snr"] == snr]
            cells = []
            for key, fmt in (("test_mse", "{:.4g}"), ("rank_corr", "{:.3f}"), ("regret_bps", "{:.2f}")):
                v = np.array([r[key] for r in rs])
                cells.append(f"{fmt.format(v.mean())} ({fmt.format(v.std(ddof=1) if len(v) > 1 else 0)})")
            print(f"{loss_name:<8} {snr:>6}  {cells[0]:>16}  {cells[1]:>15}  {cells[2]:>15}")


if __name__ == "__main__":
    main()
