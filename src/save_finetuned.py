"""Retrain the chosen fine-tuned runs and save their weights (for probing).

    python src/save_finetuned.py test2025_chronos test2025_ttm test2025_timesfm --seeds 0

For each sweep, every (model, optimizer, loss) cell's chosen grid point, the one in the
2025 tables, is retrained at the given seeds with experiment.run_one: same settings, seed,
data and training code, but the trained model is kept. Writes to results/<name>/weights/
(gitignored: the models were trained on CRSP data):

  <run>.pt    the model's state_dict; load it with load(<run>.pt)
  <run>.npy   the retrained model's 2025 test forecasts
  <run>.json  the run's settings, and how close the retrained model is to the original:
              validation loss and best epoch of both, and agreement of their 2025 forecasts

GPU training is not bit-for-bit repeatable, so a retrained model is close to, not identical
to, the one behind the tables; the .json says how close. A run with a .json is skipped, so
a killed job resumes.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import experiment
import foundation
import train
from grid_sweep import FIXED, TASK
from run_sweep import parse_seeds
from table_2025 import K, ROOT, load_runs


def chosen(name, seeds, root=ROOT):
    """The fine-tuned (not zero-shot) pretrained-model runs behind the tables, at the given seeds."""
    return [r for r in load_runs(name, root)
            if r.get("model") in foundation.MODELS and r["lr"] > 0 and r["seed"] in seeds]


@contextmanager
def keep_models(kept):
    """While active, every model train.fit returns is also appended to kept."""
    fit = train.fit

    def fit_and_keep(*args, **kwargs):
        model, info = fit(*args, **kwargs)
        kept.append(model)
        return model, info

    train.fit = fit_and_keep
    try:
        yield
    finally:
        train.fit = fit


def agreement(a, b, k=K):
    """How close two (days, stocks) forecast arrays are: NaN where a stock is ineligible."""
    m = np.isfinite(a) & np.isfinite(b)
    overlap = []
    for x, y, ok in zip(a, b, m):
        j = np.flatnonzero(ok)
        kk = min(k, len(j))
        lo = lambda s: set(j[np.argsort(s[j], kind="stable")[:kk]])  # noqa: E731
        overlap.append(len(lo(x) & lo(y)) / kk)
    return {"max_abs_diff": float(np.abs(a[m] - b[m]).max()), "corr": float(np.corrcoef(a[m], b[m])[0, 1]),
            "bottom_k_overlap": float(np.mean(overlap))}


def save_run(r, out_dir, fit_kwargs):
    """Retrain run r; write its weights, forecasts and a record to out_dir."""
    run = {k: r[k] for k in (*TASK, *FIXED) if k in r}
    stem = r["forecast_file"][:-len(".npy")]
    if (out_dir / f"{stem}.json").exists():
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    try:
        with keep_models(kept):
            new = experiment.run_one({**run, "forecast_dir": str(out_dir)}, **fit_kwargs)
    except FloatingPointError as e:   # diverged this time; recorded so a resubmission skips it
        rec = {"run": run, "method": r["method"], "status": "diverged", "error": str(e)}
        (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1))
        return rec
    model, = kept
    tmp = out_dir / f"{stem}.pt.tmp"
    torch.save(model.state_dict(), tmp)
    tmp.replace(out_dir / f"{stem}.pt")
    original = np.load(r["dir"] / "forecasts" / r["forecast_file"]).astype(float)
    retrained = np.load(out_dir / r["forecast_file"]).astype(float)
    rec = {"run": run, "fit": fit_kwargs, "model": r["model"], "method": r["method"], "lags": model.mean.shape[0],
           "status": "ok", "weights": f"{stem}.pt", "forecasts": r["forecast_file"],
           "original": {k: r.get(k) for k in ("val_loss", "best_epoch", "epochs_run", "val_nmse")},
           "retrained": {k: new.get(k) for k in ("val_loss", "best_epoch", "epochs_run", "val_nmse", "seconds")},
           "test_forecasts_vs_original": agreement(original, retrained), "git_commit": experiment.git_commit()}
    (out_dir / f"{stem}.json").write_text(json.dumps(rec, indent=1))
    return rec


def load(path):
    """A saved fine-tuned model, in eval mode on the GPU if there is one. Its pretrained
    network, for hooks, is .net; calling the model maps z-scored lags to log variance.
    Needs the 2025 panel (to undo the z-scoring) and the pretrained weights in HF_HOME."""
    path = Path(path)
    rec = json.loads(path.with_suffix(".json").read_text())
    m = foundation.MODELS[rec["model"]](rec["lags"])
    m.load_state_dict(torch.load(path, map_location=foundation.device(), weights_only=True))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="results/<name> directories")
    ap.add_argument("--seeds", default="0", help="e.g. 0 or 0-2")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    for name in args.names:
        d = ROOT / "results" / name
        fit_kwargs = json.loads((d / "config.json").read_text()).get("fit", {})
        runs = chosen(name, seeds)
        print(f"{name}: {len(runs)} runs at seeds {seeds}", flush=True)
        for r in runs:
            rec = save_run(r, d / "weights", fit_kwargs)
            if rec is None:
                print(f"  {r['method']} seed {r['seed']}: already saved", flush=True)
                continue
            if rec.get("status") == "diverged":
                print(f"  {r['method']} seed {r['seed']}: DIVERGED when retrained, no weights saved", flush=True)
                continue
            a, o, n = rec["test_forecasts_vs_original"], rec["original"], rec["retrained"]
            print(f"  {r['method']} seed {r['seed']} lr {r['lr']:g}: val loss {o['val_loss']:.5f} -> {n['val_loss']:.5f}, "
                  f"best epoch {o['best_epoch']} -> {n['best_epoch']}, 2025 forecasts corr {a['corr']:.5f}, "
                  f"bottom-{K} overlap {a['bottom_k_overlap']:.3f}, {n['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
