"""Data and numbers for the impulse-response figures (impulse.py, impulse_refit.py).

    python src/impulse_figures.py            # -> figures/impulse/*.dat, prints summaries

Every surface is put in log-variance units with its run's validation calibration (b > 0)
and centered at delta = 0, the all-mean input:  response(k, delta) = b (R(k, delta) - R(k, 0)),
so surfaces of losses that do not learn the level or scale (pairwise, SPO+) are comparable.
Runs: AdamW, the seed with the median validation loss of its cell ("median"); the next seed
up ("second") gives the seed-to-seed noise floor. Lags are written as days ago + 1 (1 = today)
for a log axis, plus the paper's input position (0-99, 99 = today) for the 3-D showcase.

Files (pgfplots tables, scanlines by delta):
  surf_<model>_<loss>.dat          days delta response              (Figure A)
  diff_<model>_<loss>.dat          days delta response - MSE's      (Figure C)
  diff_<model>_seed.dat            days delta median - second, MSE  (Figure C, noise floor)
  today_<model>.dat                delta, one column per loss, and realistic_<loss>  (Figure B)
  show_<model>_<loss>.dat          position delta calibrated level, thinned  (3-D showcase)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import impulse
from grid_analysis import load

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "impulse"
OUT = ROOT / "figures" / "impulse"
LOSSES = ("mse", "qlike", "pairwise", "dfl")
MODELS = ("linear", "mlp", "cnn", "lstm")
GRIDS = {"linear": "grid_paper_fixed", "mlp": "grid_paper_fixed", "cnn": "grid_paper_seq_cnn",
         "lstm": "grid_paper_seq_lstm"}
OPT = "adamw"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def picks():
    """(model, loss, role) -> run record with cal_b, impulse_file, test_turnover."""
    out = {}
    lin = pd.DataFrame(read(RES / "linear.jsonl"))
    if len(lin):
        ref = load(GRIDS["linear"])[0]
        ref = ref[(ref.model == "linear") & (ref.optimizer == OPT)]
        for loss, g in ref.groupby("loss"):
            g = g.sort_values("val_loss").reset_index(drop=True)
            mid = len(g) // 2
            for i, role in ((mid, "median"), (min(mid + 1, len(g) - 1), "second")):
                r = lin[(lin.optimizer == OPT) & (lin.loss == loss) & (lin.seed == g.seed[i])].iloc[0]
                out[("linear", loss, role)] = r.to_dict()
    for model in MODELS[1:]:
        for r in read(RES / f"runs_{model}.jsonl"):
            if r.get("status", "ok") == "ok" and r["optimizer"] == OPT:
                out[(model, r["loss"], r["role"])] = r
    return out


def response(r):
    z = np.load(RES / "surfaces" / r["impulse_file"])
    s, d = z["surface"], z["deltas"]
    zero = int(np.flatnonzero(d == 0)[0])
    return d, r["cal_b"] * (s - s[zero]), r["cal_a"] + r["cal_b"] * s, z["real_deltas"], r["cal_b"] * z["realistic"]


DAYS = np.r_[1:23, 24:51:2, 55:101:5]  # columns kept for the log axis: every day up to 22, then thinner


def write_grid(path, deltas, z):
    """pgfplots matrix plot: x = days ago (1 = today), y = delta (every other), z is (deltas,
    positions) with position p - 1 = today. Columns thinned to DAYS, rows to steps of 0.4."""
    p = z.shape[1]
    with open(path, "w") as f:
        f.write("days delta z\n")
        for j in range(0, len(deltas), 2):
            for day in DAYS:
                f.write(f"{day} {deltas[j]:g} {z[j, p - day]:.5f}\n")
            f.write("\n")


def summary(d, resp, rd, real):
    today = resp[:, -1]
    i = np.flatnonzero(np.isclose(np.abs(d), 0.2))
    slope = (today[i[1]] - today[i[0]]) / (d[i[1]] - d[i[0]])
    fit = np.polyval(np.polyfit(d, today, 1), d)
    nonlin = 1 - np.sum((today - fit) ** 2) / np.sum((today - today.mean()) ** 2)
    one = np.abs(resp[np.isclose(d, 1)][0]) + np.abs(resp[np.isclose(d, -1)][0])
    j = np.flatnonzero(np.isclose(np.abs(rd), 0.5))
    return {"today_slope": slope, "today_nonlinearity": 1 - nonlin,
            "recency_last5": one[-5:].sum() / one.sum(), "realistic_slope": (real[j[1]] - real[j[0]]) / 1.0,
            "response_at_+4": today[-1], "response_at_-4": today[0]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = picks()
    rows, keep = [], {}
    for (model, loss, role), r in sorted(runs.items()):
        d, resp, level, rd, real = response(r)
        keep[(model, loss, role)] = (d, resp, level, rd, real)
        rows.append({"model": model, "loss": loss, "role": role, "seed": r["seed"],
                     "turnover": r["test_turnover"], **summary(d, resp, rd, real)})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))

    zmax = {}
    for (model, loss, role), (d, resp, level, rd, real) in keep.items():
        if role != "median":
            continue
        write_grid(OUT / f"surf_{model}_{loss}.dat", d, resp)
        zmax.setdefault("surf", []).append(np.abs(resp).max())
        base = keep.get((model, "mse", "median"))
        if base is not None and loss != "mse":
            write_grid(OUT / f"diff_{model}_{loss}.dat", d, resp - base[1])
            zmax.setdefault("diff", []).append(np.abs(resp - base[1]).max())
    for model in MODELS:
        a, b = keep.get((model, "mse", "median")), keep.get((model, "mse", "second"))
        if a and b:
            write_grid(OUT / f"diff_{model}_seed.dat", a[0], a[1] - b[1])
            zmax.setdefault("diff", []).append(np.abs(a[1] - b[1]).max())
        cols = {loss: keep[(model, loss, "median")] for loss in LOSSES if (model, loss, "median") in keep}
        if cols:
            d = next(iter(cols.values()))[0]
            today = pd.DataFrame({"delta": d, **{loss: v[1][:, -1] for loss, v in cols.items()}})
            rd = next(iter(cols.values()))[3]
            real = pd.DataFrame({"delta": rd, **{f"realistic_{loss}": v[4] for loss, v in cols.items()}})
            today.merge(real, on="delta", how="left").to_csv(OUT / f"today_{model}.dat", sep=" ",
                                                              index=False, na_rep="nan", float_format="%.5f")
        if (model, "mse", "median") in keep:
            d, _, level, _, _ = keep[(model, "mse", "median")]
            with open(OUT / f"show_{model}_mse.dat", "w") as f:
                f.write("position delta z\n")
                for j in range(0, len(d), 2):
                    for k in range(0, level.shape[1], 2):
                        f.write(f"{k} {d[j]:g} {level[j, k]:.5f}\n")
                    f.write("\n")
    for k, v in zmax.items():
        print(f"max |{k}| = {max(v):.4f}")
    t.to_csv(OUT / "summary.csv", index=False)
    print("spearman(today_slope, turnover), median runs:",
          round(t[t.role == "median"][["today_slope", "turnover"]].corr("spearman").iloc[0, 1], 3))


if __name__ == "__main__":
    main()
