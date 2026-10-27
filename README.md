# 9520_final_project

9.520 final project (Kailey Simons, Angela Yuan): which predictive objective matters for
downstream portfolio decisions. See `plan.tex`.

## Setup

```
pip install -r requirements.txt
```

## Layout

```
plan.tex                 project plan
configs/                 sweep grids (pilot.json, smoke.json)
data/raw/                unmodified Fama-French downloads; provenance in data/raw/SOURCES.md
data/calibration/        noise-model calibration (FF25, 1963-07 to 1994-12)
data/synthetic/          generated seed files (not committed; regenerate below)
src/data.py              Fama-French reader and calibration
src/synthetic.py         synthetic generator and get_dataset()
src/make_synthetic.py    writes synthetic seed files
src/rules.py             decision rules: equal-weight top-k, long-only MVO
src/qp.py                batched MVO solver, differentiable in the scores
src/metrics.py           regret, normalized regret, cs-MSE, rank correlation, cutoff stats
src/losses.py            MSE (demeaned), ListMLE, SPO+ (top-k), QP regret (MVO)
src/model.py             MLP shared across assets (5 features -> 1 score)
src/train.py             training with validation-based selection; MVO score calibration
src/experiment.py        one run: (seed, SNR, T, rule, loss) -> metrics
src/run_sweep.py         grid of runs from a config -> results/<name>/runs.jsonl
src/plots.py             figures and summary tables -> figures/<name>/
results/                 sweep outputs (one JSON line per run)
figures/                 plots and summary.md per sweep
tests/                   checks for every module above
```

## Synthetic data

```
python src/make_synthetic.py --seeds 0-19 --rule linear
```

Output is deterministic in the seed. Load one experiment's data with

```python
import synthetic
d = synthetic.get_dataset(seed=3, snr=0.02, T=240)   # x_*, r_*, mu_*, Sigma, ...
```

Models may use `x_*`, `r_*`, and `Sigma`; `mu_*` (true expected returns) is for evaluation only.

## Experiments

One run, printed as JSON:

```
python src/experiment.py --seed 3 --snr 0.1 --T 240 --rule topk --loss dfl
```

A sweep (resumable: rerunning skips finished runs), then its figures and summary:

```
python src/run_sweep.py configs/pilot.json --workers 2
python src/plots.py pilot
```

`loss` is `mse`, `listmle`, or `dfl` (the rule's decision-focused loss: SPO+ for top-k,
QP regret for MVO).

## Design choices

These are fixed before looking at model results, as `plan.tex` asks.

- **Rules.** Top-k uses k = 5 (top 20% of 25). MVO uses lambda = 10 with the calibrated
  Sigma, long-only and fully invested.
- **Choice of lambda.** Long-only MVO on FF25 is concentrated: minimum variance holds 4 of
  the 25 portfolios. Small lambda makes the oracle all-in on one asset in many months
  (MVO then behaves like top-1, and QP regret has zero gradient there); large lambda
  makes it nearly minimum variance, so forecasts barely matter. At lambda = 10 the oracle
  holds 2-4 assets at mid SNR, and its edge over minimum variance (6 / 20 / 73 / 219 bp
  per month at SNR 0.005 / 0.02 / 0.1 / 0.5) is comparable to top-5's edge over equal
  weight (21 / 43 / 96 / 214 bp).
- **MSE on demeaned returns.** Each month's cross-asset average is removed from scores and
  returns. The common shock has about 6x the cross-sectional variance on FF25 and no
  per-asset feature explains it; the other losses are shift-invariant and never see it.
- **Validation selection.** Epochs (early stopping, patience 20) and the hyperparameter
  grid (lr x weight decay) are chosen by each loss's own validation loss
  (`train.SELECT_BY`). Selecting by validation realized utility was tried first: on MVO
  it stops training after 2-3 epochs, because 48 months of realized utility of a 2-4
  asset portfolio are too noisy to rank epochs. Both criteria are recorded per run.
- **Paired comparisons.** All losses share data, network initialization, and minibatch
  order at a given (seed, T), so differences between losses are paired by seed.
- **MVO solver.** `qp.py` solves all months at once with an active-set method and
  differentiates the final KKT solve; tests check it against cvxpy (solutions),
  cvxpylayers and finite differences (gradients), and the closed form P / (2 lambda).

## Tests

```
python -m pytest tests
```
