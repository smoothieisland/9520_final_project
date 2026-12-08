"""Ensembles of tied forecasters: average saved test forecasts and score the average.

    python src/ensemble.py                  # run on a compute node (loads ~1.6 GB of forecasts)
    python src/ensemble.py --check-only     # only check that rescoring members reproduces them

Members are the 313 final runs of the main grid (grid_paper_fixed + the CNN and LSTM grids,
with the report's exclusions). Each member's saved test forecast is first put on the
log-variance scale with its own validation calibration a + b s (cal_a, cal_b in its record),
so losses that do not learn the level (pairwise, SPO+) can be averaged with those that do;
for b > 0 this leaves the member's portfolio unchanged. The ensemble is the plain mean of the
calibrated forecasts, scored with experiment.evaluate, the code that scored every run. Its NMSE
is not recalibrated (validation forecasts are not saved), so it is comparable to the members'
test_nmse_cal and, if anything, slightly pessimistic for the ensemble.

Ensemble types (what is averaged; everything else is held fixed, so each type is replicated):
  seed       : the seeds of one model x optimizer x loss cell            (K <= 5)
  optimizer  : the optimizers, at one model x loss x seed                 (K <= 4)
  loss       : the losses, at one model x optimizer x seed                (K <= 4)
  model      : the models, at one optimizer x loss x seed                 (K <= 4)
  all_model  : every run of one model                                     (K ~ 80)
  all        : every run                                                  (K = 313)
The groupings are fixed in advance and nothing is chosen on test.

For each ensemble: its metrics, the mean and best of its members' metrics, and, for linear and
MLP ensembles within one model x loss, the regret the turnover-penalty runs of that model x loss
reach at the same turnover (interpolated over lambda; NaN outside the penalty curve's range).
That comparison is approximate: the penalty runs use AdamW only and consecutive-day batches.

Writes results/ensemble/{ensembles.csv, summary.txt}.
"""

import threads  # noqa: F401  (first: caps BLAS threads)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import experiment
import panel
from checkpoint_figures import excluded
from grid_analysis import FACTORS, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ensemble"
GRIDS = ("grid_paper_fixed", "grid_paper_seq_cnn", "grid_paper_seq_lstm")
EXCLUDE = {("linear", "sgd", "qlike"), ("lstm", "adamw", "mse", "4"), ("lstm", "sgd", "dfl", "3")}
TYPES = {"seed": ["model", "optimizer", "loss"], "optimizer": ["model", "loss", "seed"],
         "loss": ["model", "optimizer", "seed"], "model": ["optimizer", "loss", "seed"],
         "all_model": ["model"], "all": []}
# metric: (column in a member's record, column of evaluate's output for a calibrated forecast)
METRICS = {"nmse_cal": ("test_nmse_cal", "test_nmse"), "rank_corr": ("test_rank_corr",) * 2,
           "norm_regret": ("test_norm_regret",) * 2, "turnover": ("test_turnover",) * 2,
           "ann_vol": ("test_ann_vol",) * 2, "sharpe": ("test_sharpe",) * 2,
           "net_sharpe": ("test_net_sharpe",) * 2}
LOWER_BETTER = {"nmse_cal", "norm_regret", "turnover", "ann_vol"}


def members():
    runs = pd.concat([load(g)[0].assign(grid=g) for g in GRIDS], ignore_index=True)
    runs = runs[~excluded(runs, EXCLUDE)].reset_index(drop=True)
    if (runs["cal_b"] <= 0).any():
        raise ValueError("a member has a non-positive calibration slope")
    return runs


class Scorer:
    def __init__(self, runs):
        cfg = json.loads((ROOT / "results" / GRIDS[0] / "config.json").read_text())
        self.data = panel.get(cfg["h"], cfg["pipeline"])
        self.rule = experiment.make_rules(cfg, self.data)["test"]
        self.days = self.data.days("test")
        self.mask = self.data.mask[self.days]
        self.runs, self._cache = runs, {}

    def forecast(self, i):
        """Member i's calibrated test forecast, NaN off the test mask."""
        if i not in self._cache:
            r = self.runs.loc[i]
            s = np.load(ROOT / "results" / r["grid"] / "forecasts" / r["forecast_file"])
            if s.shape != self.mask.shape:
                raise ValueError(f"{r['forecast_file']}: shape {s.shape}, expected {self.mask.shape}")
            self._cache[i] = (r["cal_a"] + r["cal_b"] * s).astype(np.float32)
        return self._cache[i]

    def score(self, idx):
        s = np.mean([self.forecast(i) for i in idx], axis=0, dtype=np.float64)
        if np.isnan(s[self.mask]).any():
            raise ValueError("a member forecast is missing on a test row")
        out = experiment.evaluate(self.rule, self.data, np.nan_to_num(s), self.days, "test_")
        out["test_net_sharpe"] = out["test_net_ann_return"] / out["test_ann_vol"]
        return {m: out[c[1]] for m, c in METRICS.items()}


def check(scorer, n):
    """Rescoring a single member must reproduce its recorded metrics."""
    for i in scorer.runs.sample(n, random_state=0).index:
        got, r = scorer.score([i]), scorer.runs.loc[i]
        for m, (col, _) in METRICS.items():
            if not np.isclose(got[m], r[col], rtol=1e-3, atol=1e-4):
                raise AssertionError(f"run {i} {m}: rescored {got[m]:.6f}, recorded {r[col]:.6f}")
        print(f"check ok: {r['model']} {r['optimizer']} {r['loss']} seed {r['seed']}", flush=True)


def penalty_curves():
    """(model, loss) -> (turnover, regret) of the penalty runs, mean over seeds, by lambda."""
    try:
        import penalty_figures
        d, _ = penalty_figures.load()
    except (FileNotFoundError, AssertionError) as e:
        print(f"no penalty comparison: {e}")
        return {}
    m = d.groupby(["model", "loss", "turnover_lambda"])[["test_turnover", "test_norm_regret"]].mean()
    out = {}
    for (model, loss), g in m.groupby(level=[0, 1]):
        g = g.sort_values("test_turnover")
        out[(model, loss)] = (g["test_turnover"].to_numpy(), g["test_norm_regret"].to_numpy())
    return out


def penalty_regret(curves, model, loss, turnover):
    if (model, loss) not in curves:
        return np.nan
    t, r = curves[(model, loss)]
    return float(np.interp(turnover, t, r)) if t[0] <= turnover <= t[-1] else np.nan


def ensembles(scorer, curves):
    runs, rows = scorer.runs, []
    for kind, keys in TYPES.items():
        groups = runs.groupby(keys if len(keys) > 1 else keys[0]).groups.items() if keys else [((), runs.index)]
        for key, idx in groups:
            if len(idx) < 2:
                continue
            key = key if isinstance(key, tuple) else (key,)
            mem = runs.loc[idx]
            row = {"type": kind, **dict(zip(keys, key)), "K": len(idx), **scorer.score(list(idx))}
            for m, (col, _) in METRICS.items():
                row[f"{m}_members"] = mem[col].mean()
                row[f"{m}_best"] = mem[col].min() if m in LOWER_BETTER else mem[col].max()
            one = lambda f: mem[f].iloc[0] if mem[f].nunique() == 1 else None  # noqa: E731
            if one("model") in ("linear", "mlp") and one("loss"):
                row["penalty_regret"] = penalty_regret(curves, one("model"), one("loss"), row["turnover"])
            rows.append(row)
            print(f"{kind:9s} {key} K={len(idx)}: turnover {row['turnover_members']:.4f} -> "
                  f"{row['turnover']:.4f}, cal NMSE {row['nmse_cal_members']:.4f} -> {row['nmse_cal']:.4f}",
                  flush=True)
    return pd.DataFrame(rows)


def summary(t):
    lines = ["Ensemble minus the mean of its members (mean over ensembles of a type, 95% t interval)"]
    for kind, g in t.groupby("type", sort=False):
        parts = []
        for m in METRICS:
            d = g[m] - g[f"{m}_members"]
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            parts.append(f"{m} {d.mean():+.4f} ± {half:.4f}")
        beats = (g["nmse_cal"] < g["nmse_cal_best"]).mean()
        lines.append(f"{kind} ({len(g)} ensembles, K {g.K.min()}-{g.K.max()}; NMSE below the best member "
                     f"in {beats:.0%}):\n  " + "\n  ".join(parts))
    lines.append("\nTurnover: members -> ensemble, relative change, by type and model")
    for (kind, model), g in t[t["model"].notna()].groupby(["type", "model"], sort=False):
        rel = (g["turnover"] / g["turnover_members"] - 1).mean()
        lines.append(f"  {kind:9s} {model:6s}: {g.turnover_members.mean():.4f} -> {g.turnover.mean():.4f} "
                     f"({rel:+.1%}); regret {g.norm_regret_members.mean():.4f} -> {g.norm_regret.mean():.4f}")
    if "penalty_regret" in t:
        p = t.dropna(subset=["penalty_regret"])
        lines.append(f"\nRegret at equal turnover, ensemble minus penalty curve ({len(p)} linear/MLP "
                     "ensembles within the penalty curve's range; negative = ensemble selects better)")
        for (kind, model), g in p.groupby(["type", "model"], sort=False):
            d = g["norm_regret"] - g["penalty_regret"]
            lines.append(f"  {kind:9s} {model:6s}: {d.mean():+.4f} (n {len(d)}, range {d.min():+.4f} to {d.max():+.4f})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=3, help="members to rescore as a check first")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    runs = members()
    print(f"{len(runs)} members; models {sorted(runs.model.unique())}", flush=True)
    scorer = Scorer(runs)
    check(scorer, args.check)
    if args.check_only:
        return
    t = ensembles(scorer, penalty_curves())
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "ensembles.csv", index=False)
    text = summary(t)
    (OUT / "summary.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
