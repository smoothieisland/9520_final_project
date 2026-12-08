"""SHAP lag attributions, replicating Cortesi et al. (2026), Section 4.2 and Figures 4 / A5.

    python src/shap_lags.py --models linear mlp              # minutes, on a login node
    python src/shap_lags.py --models cnn lstm --threads 8    # on a compute node (slurm/shap.sbatch)
    python src/shap_lags.py --phase report                   # summaries after the runs

Replicates finNN_code/src/benchmarks/forecast.ipynb, cell 45:
  rows       : the paper's first-fold train and test matrices, in its row order (the
               (permno, target day) pairs that build_paper_cache stored), z-scored with its
               train scaler, float32.
  sampling   : rng = default_rng(0); 500 train rows (background), then 1000 test rows
               (explained), without replacement; the same rows for every model.
  explainer  : shap.DeepExplainer(model, background).shap_values(explained,
               check_additivity=False), on the model's raw output.
  summary    : mean |SHAP| per input position (the bar plots of cell 44).

Additions, not in the paper, that change none of the above: every run's additivity error
max |sum_k phi_k - (f(x) - E f(background))| is recorded (DeepLIFT has no rule for nn.LSTM,
which shap passes gradients through, so the LSTM's values need not add up), and phi times the
run's calibration slope b is summarized in log-variance units, so that losses that do not
learn the target's scale (pairwise, SPO+) can be compared.

Runs: the impulse-response runs (results/impulse), whose weights are saved: AdamW at the
median-validation seed for every model and loss (as in the paper's Appendix C.4), the next seed
up for MSE, and every MLP optimizer. A linear run's network is rebuilt from its recovered
coefficients (impulse_refit.linear_surfaces), for which DeepSHAP is exact: phi_k =
beta_k (x_k - mean background x_k).

Writes results/shap/{rows.npz, <run>.npz, runs.jsonl}.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
IMPULSE = ROOT / "results" / "impulse"
OUT = ROOT / "results" / "shap"
N_BACKGROUND, N_EXPLAIN, RNG_SEED = 500, 1000, 0   # forecast.ipynb, cell 45
MODELS = ("linear", "mlp", "cnn", "lstm")
P = 100


def paper_rows(split, data, cache):
    """(rows, 100) float32 features of a split's rows, in the paper's order: row r is stock
    cache[split_permno][r] on decision day cache[split_target_t][r] - 1, lags oldest first."""
    col = {int(p): j for j, p in enumerate(data.permnos)}
    t = np.asarray(cache[f"{split}_target_t"]) - 1
    j = np.array([col[int(p)] for p in cache[f"{split}_permno"]])
    return t, j


def features(data, t, j):
    idx = t[:, None] + np.arange(1 - len(data.x_mean), 1)
    x = (data.logv[idx, j[:, None]] - data.x_mean) / data.x_std
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def sample_rows():
    """The paper's background and explained rows; cached in results/shap/rows.npz."""
    path = OUT / "rows.npz"
    if path.exists():
        z = np.load(path)
        return z["background"], z["explain"]
    import panel
    data = panel.get(1, "paper")
    cache = np.load(panel.PAPER_CACHE)
    t_tr, j_tr = paper_rows("train", data, cache)
    t_te, j_te = paper_rows("test", data, cache)
    rng = np.random.default_rng(RNG_SEED)
    bi = rng.choice(len(t_tr), size=min(N_BACKGROUND, len(t_tr)), replace=False)
    ei = rng.choice(len(t_te), size=min(N_EXPLAIN, len(t_te)), replace=False)
    bg, ex = features(data, t_tr[bi], j_tr[bi]), features(data, t_te[ei], j_te[ei])
    # each row is one eligible stock-day of its split, so none has a missing lag
    assert data.mask[t_tr[bi], j_tr[bi]].all() and data.mask[t_te[ei], j_te[ei]].all()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, background=bg, explain=ex, background_index=bi, explain_index=ei,
             background_day=t_tr[bi], background_stock=data.permnos[j_tr[bi]],
             explain_day=t_te[ei], explain_stock=data.permnos[j_te[ei]])
    return bg, ex


class Explained(nn.Module):
    """A forecaster on (rows, 100) lags -> (rows, 1), the form DeepExplainer takes."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).unsqueeze(-1)


def load_model(r):
    from model import make_model
    if r["model"] == "linear":
        coef = np.load(IMPULSE / "surfaces" / r["impulse_file"])["coef"]
        m = make_model("linear", P).double()
        with torch.no_grad():
            m.net[0].weight.copy_(torch.as_tensor(coef[1:])[None])
            m.net[0].bias.fill_(float(coef[0]))
        return m.eval()
    state = torch.load(IMPULSE / "surfaces" / r["impulse_file"].replace(".npz", ".pt"),
                       map_location="cpu", weights_only=True)
    m = make_model(r["model"], P)
    m = m.to(next(iter(v for k, v in state.items() if k.endswith("weight"))).dtype)
    m.load_state_dict(state)
    return m.eval()


def deep_shap(model, background, explain):
    """The paper's call: DeepExplainer on the raw output, check_additivity=False.
    Returns (phi (rows, 100), expected value, f(explained), max additivity error)."""
    import shap
    dtype = next(model.parameters()).dtype
    net = Explained(model).eval()
    bg = torch.as_tensor(background, dtype=dtype)
    ex = torch.as_tensor(explain, dtype=dtype)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explainer = shap.DeepExplainer(net, bg)
        phi = explainer.shap_values(ex, check_additivity=False)
    phi = np.asarray(phi[0] if isinstance(phi, list) else phi, dtype=np.float64).reshape(explain.shape)
    with torch.no_grad():
        fx = net(ex).double().numpy().ravel()
    ev = float(np.ravel(explainer.expected_value)[0])
    err = float(np.abs(phi.sum(1) - (fx - ev)).max())
    notes = sorted({str(w.message) for w in caught if "unrecognized" in str(w.message)})
    return phi, ev, fx, err, notes


def runs(models):
    """Run records (with cal_b, impulse_file, role) whose weights or coefficients are saved."""
    from impulse_figures import picks
    out = []
    for (model, loss, role), r in sorted(picks().items()):
        if model == "linear" and model in models:
            out.append({**r, "model": "linear", "loss": loss, "role": role})
    for model in models:
        if model == "linear":
            continue
        path = IMPULSE / f"runs_{model}.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            r = json.loads(line)
            if r.get("status", "ok") == "ok" and r.get("impulse_file"):
                out.append(r)
    return out


def summarize(r, phi, ev, fx, err, notes, seconds):
    imp = np.abs(phi).mean(0)                    # mean |SHAP| per position, oldest first
    share = imp / imp.sum()
    b = float(r["cal_b"])
    return {"model": r["model"], "optimizer": r["optimizer"], "loss": r["loss"],
            "role": r.get("role", ""), "seed": int(r["seed"]), "cal_b": b,
            "test_turnover": r.get("test_turnover"), "expected_value": ev,
            "additivity_max_err": err, "additivity_rel_err": err / max(float(np.std(fx)), 1e-12),
            "unrecognized_modules": notes, "top5_positions": [int(k) for k in np.argsort(-imp)[:5]],
            "share_today": float(share[-1]), "share_last5": float(share[-5:].sum()),
            "share_last22": float(share[-22:].sum()), "mean_abs_cal": float(b * imp.sum()),
            "seconds": round(seconds, 1)}


def explain(models, overwrite=False):
    bg, ex = sample_rows()
    print(f"background {bg.shape}, explained {ex.shape}", flush=True)
    log = OUT / "runs.jsonl"
    done = set()
    if log.exists() and not overwrite:
        done = {json.loads(line)["file"] for line in log.read_text().splitlines() if line}
    for r in runs(models):
        name = r["impulse_file"].removesuffix(".npz")
        if f"{name}.npz" in done:
            continue
        t0 = time.time()
        phi, ev, fx, err, notes = deep_shap(load_model(r), bg, ex)
        np.savez(OUT / f"{name}.npz", shap=phi.astype(np.float32), expected_value=ev, f_explain=fx,
                 cal_b=float(r["cal_b"]))
        s = {"file": f"{name}.npz", **summarize(r, phi, ev, fx, err, notes, time.time() - t0)}
        with log.open("a") as f:
            f.write(json.dumps(s) + "\n")
        print(f"{r['model']:6s} {r['optimizer']:5s} {r['loss']:8s} {s['role']:6s} seed {s['seed']}: "
              f"top positions {s['top5_positions']}, last-5 share {s['share_last5']:.3f}, "
              f"additivity rel. error {s['additivity_rel_err']:.1e} ({s['seconds']:.0f} s)", flush=True)


def report():
    import pandas as pd
    t = pd.read_json(OUT / "runs.jsonl", lines=True)
    pd.set_option("display.width", 200)
    cols = ["model", "optimizer", "loss", "role", "seed", "share_today", "share_last5", "share_last22",
            "mean_abs_cal", "additivity_rel_err", "test_turnover"]
    print(t[cols].sort_values(["model", "optimizer", "loss", "role"]).round(4).to_string(index=False))
    m = t[(t.optimizer == "adamw") & (t.role == "median")]
    if len(m) > 2:
        print("spearman(share_last5, turnover), AdamW median runs:",
              round(m[["share_last5", "test_turnover"]].corr("spearman").iloc[0, 1], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["explain", "report"], default="explain")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.phase == "explain":
        explain(args.models, args.overwrite)
    report()


if __name__ == "__main__":
    main()
