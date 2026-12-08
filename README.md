# 9520_final_project

9.520 final project (Kailey Simons, Angela Yuan): which predictive objective matters for
downstream portfolio decisions. See `updated_plan.tex` (volatility forecasts; `plan.tex` is
the original returns plan).

## Setup

```
pip install -r requirements.txt
```

## Layout

```
updated_plan.tex         project plan (volatility); plan.tex is the original returns plan
checkpoint.tex           Oct 30 checkpoint: main grid setup, results, analysis
data/raw/                unmodified Fama-French downloads; provenance in data/raw/SOURCES.md
data/raw/crsp/           CRSP S&P 500 downloads (licensed: CSVs not committed)
src/download_crsp.py     pulls S&P 500 stock data from CRSP via WRDS -> data/raw/crsp/
src/volatility.py        daily Garman-Klass variance matrix, replicating Cortesi et al. -> data/processed/
src/windows.py           the paper's splits, lag windows, and OLS benchmark (NMSE replication)
src/panel.py             decision panel: 100-lag features, h-day targets, eligibility masks, correlations
src/normalization_and_splits.py  the paper's walk-forward splits, clipping and scaling (Kailey's port)
src/baselines_walkforward.py  closed-form and no-fit baselines on that split -> volatility_predictions/
src/evaluate.py          portfolio evaluation of those forecasts (top-k, inverse variance) -> portfolio_results/
src/data.py              Fama-French reader
src/rules.py             decision rules: equal-weight bottom-k, long-only minimum variance
src/qp.py                batched long-only QP solver, differentiable in the forecasts
src/losses.py            MSE, QLIKE, pairwise (RankNet), ListMLE, SPO+ (bottom-k), QP regret (min-var)
src/model.py             linear model and MLP shared across stocks (100 lags -> forecast log variance)
src/optim.py             SGD, SGD + momentum, AdamW, Muon
src/train.py             training with validation-based selection; min-var dispersion calibration
src/baselines.py         trailing volatility, HAR, OLS forecasts
src/metrics.py           regret, normalized regret, NMSE, QLIKE, rank correlation, cutoff stats, backtest
src/experiment.py        one run -> a flat record of settings and metrics
src/run_sweep.py         resumable grid of runs from configs/*.json -> results/<name>/runs.jsonl
src/plots.py             figures and summary tables -> figures/<name>/
src/grid_sweep.py        main grid (model x optimizer x loss x seed): tune at seed 0, refit other seeds
src/grid_analysis.py     main-grid tables, variance shares, disagreement, figures
src/panel_2025.py        2025 test year: train to 2022, val 2023-24, test 2025 (filtered and unfiltered)
src/baselines_2025.py    extra baselines: 22- and 100-day means, EWMA, ridge
src/foundation.py        pretrained Chronos-Bolt Small, TTM r2.1, TimesFM 1.0 as score models
src/table_2025.py        2025 tables with block-bootstrap intervals -> results/test2025_tables/
src/save_finetuned.py    retrain the chosen fine-tuned runs and save their weights (cluster only)
slurm/                   batch scripts (run sweeps on compute nodes, not the login node)
src/threads.py           caps BLAS threads at the slice's 4 CPUs (import first)
tests/                   checks for every module above
```

## Running experiments

Build `data/processed/` once (`python src/volatility.py`), then:

```
python src/panel.py --h 21                       # split dates, eligibility, correlations
python src/experiment.py --rule bottomk --loss mse --h 21
python src/run_sweep.py configs/smoke.json       # 12 quick runs, ~10 min: checks the plumbing
python src/run_sweep.py configs/core.json --workers 3
python src/plots.py core
```

`configs/core.json` is the plan's core grid (h = 21, 5, 1; both rules; three losses x 5
seeds plus three baselines; training share 1, 0.5, 0.25). Sweeps resume where they
stopped. On this node's slice (4 CPUs, 10 GB) use at most 3 workers: each holds about
0.5 GB of panel data.

### Main grid (checkpoint)

```
sbatch slurm/grid.sbatch                          # configs/grid.json: 448 tuning fits + 128 seed refits
python src/grid_analysis.py grid                  # tables -> results/grid/tables, figures -> figures/grid
```

Next-day target, equal-weight bottom 100, models {linear, MLP} x optimizers {SGD, SGD +
momentum, AdamW, Muon} x losses {MSE, QLIKE, pairwise, SPO+} x seeds 0-4. Each cell's
learning rate and weight decay are chosen at seed 0 by the loss's own validation loss and
reused for seeds 1-4. Test forecasts are saved to results/grid/forecasts/ (gitignored).

### Main grid on the paper's pipeline

```
sbatch slurm/paper_cache.sbatch                   # data/processed/paper_panel_h1.npz (~20 GB RAM)
CONFIG=configs/grid_paper.json sbatch slurm/grid.sbatch
python src/grid_analysis.py grid_paper
```

Same grid, but the data come from `src/normalization_and_splits.py` (port of Cortesi et
al.'s WFCVGenerator; their code is cloned, gitignored, in `finNN_code/`): windows stay
inside each split, rows with any lag or target outside the training 0.1/99.9 percentiles
are dropped (also on test, as in the paper), and features are log v scaled per lag. Runs
also report the paper's portfolio (`test_paper_q1_*`: equal-weight bottom quintile,
turnover without drift; `financial_tests/empiricals.py`).

## S&P 500 data (CRSP via WRDS)

Needs a WRDS account (MIT: Kerberos access, or register via Sloan Technology Services,
stshelp@mit.edu). CRSP data are licensed, so the CSVs are git-ignored; only the provenance
file `data/raw/crsp/SOURCES.md` is committed.

```
python src/download_crsp.py --dry-run                         # show the SQL
python src/download_crsp.py --user YOUR_WRDS_USERNAME          # monthly, 1963-07 to 2024-12
python src/download_crsp.py --user YOUR_WRDS_USERNAME --paper  # daily, as in Cortesi et al.
```

## Design choices

- **Target and units.** The network predicts log of the average Garman-Klass variance over
  the next h days; rules act on volatility exp(s/2). Bottom-k regret is in annualized
  volatility; min-var regret in portfolio variance. Regret is hindsight regret (realized
  variance is a noisy proxy for the true one).
- **Winsorizing, not dropping.** v is clipped to the 0.1/99.9 training percentiles. The
  paper drops samples whose target is extreme, which would remove stocks from the decision
  universe using future data.
- **Eligibility.** Members with all 100 lags and at least one target day. Requiring the
  target day looks ahead by one day of index membership only.
- **Correlation for min-var.** Pairwise sample correlation shrunk halfway to the mean
  correlation (`shrink`), eigenvalues floored, fixed within a split: the training split's
  own returns for training, the 252 days before validation / test otherwise.
- **Strides.** Targets of neighboring days overlap (h = 21), so training and validation use
  every 5th day in `core.json`; test metrics use every test day, and the backtest
  rebalances every h days.
- **Validation selection.** Epochs (early stopping, patience 10, at most 100) and the
  hyperparameter grid (lr x weight decay) are chosen by each loss's own validation loss
  (`train.SELECT_BY`); for min-var the validation loss uses the validation correlation.
  On the earlier FF25 study, selecting by validation realized utility stopped MVO training
  after 2-3 epochs because it was too noisy to rank epochs.
- **QP solver.** `qp.py` solves all days at once with an active-set method and
  differentiates the final KKT solve, in the forecasts' per-row scaling for min-var; tests
  check it against cvxpy, cvxpylayers, scipy, and finite differences.
- **Threads.** Never call `torch.set_num_threads`: after numpy and torch are both loaded it
  breaks torch's batched LU solves here. Thread counts come from `threads.py`.

## Tests

```
python -m pytest tests
```
