# 9520_final_project

9.520 final project (Kailey Simons, Angela Yuan): which predictive objective matters for
downstream portfolio decisions. S&P 500 next-day volatility forecasters that tie on forecast
error can trade very differently; we ask whether the model, optimizer, or training loss
drives the difference, on the data and pipeline of Cortesi et al. (2026, arXiv:2603.02620).

## Setup

```
pip install -r requirements.txt            # Python 3.11; the grid, penalty, impulse and SHAP experiments
pip install -r requirements-2025.txt       # separate environment for the 2025 test year and pretrained models
```

## Layout

```
data/raw/                unmodified Fama-French downloads; provenance in data/raw/SOURCES.md
data/raw/crsp/           CRSP S&P 500 downloads (licensed: CSVs not committed; SOURCES*.md are)
src/download_crsp.py     pulls S&P 500 stock data from CRSP via WRDS -> data/raw/crsp/
src/volatility.py        daily Garman-Klass variance matrix, replicating Cortesi et al. -> data/processed/
src/windows.py           the paper's splits, lag windows, and OLS benchmark (NMSE replication)
src/normalization_and_splits.py  the paper's walk-forward splits, clipping and scaling (port of WFCVGenerator)
src/panel.py             decision panel: 100-lag features, h-day targets, eligibility masks; --pipeline paper
src/baselines_walkforward.py  closed-form and no-fit baselines on that split -> volatility_predictions/
src/evaluate.py          portfolio evaluation of those forecasts (top-k, inverse variance) -> portfolio_results/
src/data.py              Fama-French reader
src/rules.py             decision rules: equal-weight bottom-k, long-only minimum variance
src/qp.py                batched long-only QP solver, differentiable in the forecasts
src/losses.py            MSE, QLIKE, pairwise (RankNet), ListMLE, SPO+ (bottom-k), QP regret (min-var)
src/model.py             linear model and MLP shared across stocks; the paper's CNN and LSTM
src/optim.py             SGD, SGD + momentum, AdamW, Muon
src/train.py             training with validation-based selection; turnover penalty; calibration
src/baselines.py         trailing volatility, HAR, OLS forecasts
src/metrics.py           regret, NMSE, QLIKE, rank correlation, backtest, the paper's quintile portfolio
src/experiment.py        one run -> a flat record of settings and metrics
src/run_sweep.py         resumable grid of runs from configs/*.json -> results/<name>/runs.jsonl
src/plots.py             figures and summary tables -> figures/<name>/
src/grid_sweep.py        main grid (model x optimizer x loss x seed): tune at seed 0, refit other seeds
src/grid_analysis.py     main-grid tables, variance shares (ANOVA), disagreement, figures
src/checkpoint_figures.py  pooled numbers and figure data of the report (all 313 runs)
src/penalty_path.py      turnover penalty, stage 1: closed-form path of linear + MSE
src/penalty_sweep.py     turnover penalty, stage 2: model x loss x lambda x seed, trained
src/penalty_figures.py   turnover-penalty numbers, figure, and table
src/impulse.py           impulse-response surfaces of a trained forecaster (the paper's probe)
src/impulse_refit.py     refits of the grid's cells for impulse responses (no weights were saved)
src/impulse_figures.py   impulse-response figure data and summaries -> figures/impulse/
src/shap_lags.py         SHAP lag attributions (the paper's DeepExplainer setup) -> results/shap/
src/shap_figures.py      SHAP bar and profile figures -> figures/shap/
src/ensemble.py          averages of tied forecasters, rescored -> results/ensemble/
src/plot_lag_weights.py  OLS weights on the lags vs rolling-mean baselines -> figures/lag_weights/
src/slide_figures.py     presentation figures -> figures/slides/
src/panel_2025.py        2025 test year: train to 2022, val 2023-24, test 2025 (filtered and unfiltered)
src/baselines_2025.py    extra baselines: 22- and 100-day means, EWMA, ridge
src/foundation.py        pretrained Chronos-Bolt Small, TTM r2.1, TimesFM 1.0 as score models
src/table_2025.py        2025 tables with block-bootstrap intervals -> results/test2025_tables/
src/save_finetuned.py    retrain the chosen fine-tuned runs and save their weights (cluster only)
src/threads.py           caps BLAS threads at the slice's 4 CPUs (import first)
configs/                 sweep settings (grid, grid_paper_fixed, grid_paper_seq_{cnn,lstm}, turnover_penalty, test2025_*)
slurm/                   batch scripts (run sweeps on compute nodes, not the login node)
results/                 run records (tune.jsonl, seeds.jsonl, runs.jsonl), summaries, impulse surfaces
figures/                 PNG figures
tests/                   checks for every module above
```

## Experiment grids in the report and presentation

Every number in the report and presentation comes from the grids below. Settings shared by
all of them:

| Setting | Value |
|---|---|
| Data | CRSP S&P 500 daily, index members only (`crsp.msp500list`), Garman-Klass variance |
| Input | the stock's last 100 days of log variance, z-scored per lag with training statistics |
| Target | next day's log variance (h = 1) |
| Decision | each day, hold the 100 stocks with the lowest forecast, equal weight |
| Costs | 10 bps per unit of one-way turnover (net Sharpe) |
| Splits, main grid | the paper's first walk-forward fold: train 2000-2014, validation 2015-2019, test 2020-2024 (1,257-day blocks) |
| Splits, 2025 | train through 2022, validation 2023-2024, test 2025 |
| Training | batches of 32 whole days, at most 50 epochs, early stopping with patience 5 |
| Epoch and hyperparameter selection | each loss's own validation loss (turnover penalty: validation net Sharpe) |
| Tuning protocol | every grid point at seed 0; the best point per cell is refit at the other seeds |

### Grids

| Grid | Config | Models | Optimizers | Losses | Seeds | Runs | Where |
|---|---|---|---|---|---|---|---|
| Main, linear and MLP | `grid_paper_fixed.json` | linear, MLP | SGD, SGD + momentum, AdamW, Muon | MSE, QLIKE, pairwise, SPO+ | 0-4 | 160 | report Results; slides RQ1-RQ2 |
| Main, CNN | `grid_paper_seq_cnn.json` | CNN | same 4 | same 4 | 0-4 | 80 (+128 tuning fits) | same |
| Main, LSTM | `grid_paper_seq_lstm.json` | LSTM | same 4 | same 4 | 0-4 | 80 (+128 tuning fits) | same |
| Tuning source for linear and MLP | `grid.json` | linear, MLP | same 4 | same 4 | 0 (tuning) | 496 tuning fits | hyperparameters only |
| Turnover penalty | `turnover_penalty.json` (+ `_lq`) | linear, MLP | AdamW | same 4 | 0-4 | 400 (10 lambdas) | report Results (turnover penalty); slides RQ3 |
| 2025, small models | `test2025_small.json` | linear, MLP + 7 baselines | AdamW | same 4 | 0-2 | 24 + tuning | report Results and App. "Full 2025 Results"; slides RQ4 |
| 2025, zero-shot | `test2025_zeroshot.json` | Chronos-Bolt Small, TTM r2.1, TimesFM 1.0 | none | none | 0 | 4 | same |
| 2025, fine-tuned | `test2025_{chronos,ttm,timesfm}.json` | one pretrained model each | AdamW | same 4 | 0-2 | 12 each + tuning | same |

The main grid is 4 models x 4 optimizers x 4 losses x 5 seeds = 320 runs, of which 313 are
reported: the linear-SGD-QLIKE cell (still improving at the epoch limit) and two LSTM runs
that stopped after 1-2 epochs (AdamW-MSE seed 4, SGD-SPO+ seed 3) are excluded
(`checkpoint_figures.py --exclude`). Baselines in every main-grid analysis: OLS, HAR, and
trailing volatility. The 2025 grids add 22- and 100-day rolling means, EWMA, and ridge, and
the zero-shot grid also runs Chronos-Bolt on raw rather than log variance.

### Models

| Model | Architecture | Precision |
|---|---|---|
| Linear | one weight per lag plus a bias, shared across stocks | float64, CPU |
| MLP | 100 -> 32 -> 32 -> 1, ReLU, shared across stocks | float64, CPU |
| CNN | the paper's: Conv1d 64, 128, 256 channels (kernel 8, padding 1, ReLU), average-pooled to 16 positions, 512 -> 256 ReLU head | float32, GPU |
| LSTM | the paper's: two stacked LSTMs of 256 units, last hidden state, 512 -> 256 ReLU head; orthogonal recurrent, Xavier input weights, forget-gate bias 1 | float32, GPU |
| Chronos-Bolt Small, TTM r2.1, TimesFM 1.0 | pretrained; all weights fine-tuned; median or point forecast of the next day | float32, GPU |

The linear model, MLP, CNN, and LSTM map their raw output to mean + std x output of the
training target, the same fixed rescaling for every loss. Optimizer settings: SGD + momentum
uses momentum 0.9; Muon uses momentum 0.95 and 5 Newton-Schulz steps, with AdamW for biases;
weight decay is L2 for the two SGD variants and decoupled for AdamW and Muon.

### Hyperparameter search scopes

Learning rate x weight decay, searched at seed 0 for each model-optimizer-loss cell:

| Grid | Optimizer | Learning rates | Weight decay |
|---|---|---|---|
| Linear, MLP (`grid.json`; reused by `grid_paper_fixed.json`) | SGD | 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 1, 10 | 0, 1e-4 |
| | SGD + momentum | 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 1, 10 | 0, 1e-4 |
| | AdamW | 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03 | 0, 0.01 |
| | Muon | 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1 | 0, 0.01 |
| CNN, LSTM (`grid_paper_seq_*.json`) | SGD | 3e-3, 0.03, 0.1, 1 | 0, 1e-4 |
| | SGD + momentum | 1e-3, 0.01, 0.03, 0.1 | 0, 1e-4 |
| | AdamW | 1e-4, 3e-4, 1e-3, 3e-3 | 0, 0.01 |
| | Muon | 1e-4, 3e-4, 1e-3, 3e-3 | 0, 0.01 |
| Turnover penalty | AdamW | each cell's choice from the main grid (linear-QLIKE: 0.01) | each cell's choice |
| 2025, linear and MLP | AdamW | 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03 | 0, 0.01 |
| 2025, Chronos-Bolt and TimesFM | AdamW | 1e-5, 3e-5, 1e-4 | 0.01 |
| 2025, TTM | AdamW | 1e-5, 3e-5, 1e-4, 3e-4, 1e-3 | 0.01 |

Notes:

- The linear and MLP hyperparameters were chosen on `grid.json`, which uses our own
  preprocessing (winsorized, no row filter), and reused on the paper's pipeline without
  retuning (`"reuse_from": "grid"`). The CNN and LSTM were tuned on the paper's pipeline.
- A fit that diverges is skipped and the next-best point is used (CNN/LSTM tuning: 13 fits
  at the largest SGD and SGD + momentum learning rates).
- Turnover penalty: lambda in {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100}, scaled so that
  lambda = 1 weighs the penalty equal to the loss for OLS on validation. Batches are blocks of
  32 consecutive days so the penalty sees day pairs; lambda* per cell maximizes the mean
  validation net Sharpe over seeds; lambda = 0 is the control.
- The 2025 results are summarized in `results/test2025_tables/` (filtered and unfiltered
  test, with 21-day block-bootstrap intervals; `summary.md`); the per-run sweep records are
  not in this repository.

## Running experiments

Build `data/processed/` once (`python src/volatility.py`), then the main grid:

```
sbatch slurm/grid.sbatch                          # configs/grid.json: tuning for linear and MLP
sbatch slurm/paper_cache.sbatch                   # data/processed/paper_panel_h1.npz (~20 GB RAM)
CONFIG=configs/grid_paper_fixed.json sbatch slurm/grid.sbatch          # linear, MLP (hyperparameters from grid)
CONFIG=configs/grid_paper_seq_cnn.json sbatch slurm/grid_gpu.sbatch    # CNN, on GPUs
sbatch slurm/grid_gpu.sbatch                                           # LSTM (configs/grid_paper_seq_lstm.json)
python src/grid_analysis.py grid_paper_fixed      # tables -> results/<name>/tables, figures -> figures/<name>
python src/checkpoint_figures.py grid_paper_fixed grid_paper_seq_cnn grid_paper_seq_lstm   # pooled 313 runs
```

The paper's pipeline (`src/normalization_and_splits.py`, see "Replication of Cortesi et
al." below) keeps windows inside each split, drops rows with any lag or target outside the
training 0.1/99.9 percentiles (also on test, as in the paper), and scales log v per lag.
Runs also report the paper's portfolio (`test_paper_q1_*`: equal-weight bottom quintile,
turnover without drift). Sweeps resume where they stopped. Test forecasts are saved to
`results/<name>/forecasts/` (gitignored); without them, `grid_analysis.py` rebuilds every
table from `tune.jsonl`, `seeds.jsonl`, and the committed `disagreement.npz`.

### Early exploratory grids (not in the report)

```
python src/panel.py --h 21                       # split dates, eligibility, correlations
python src/experiment.py --rule bottomk --loss mse --h 21
python src/run_sweep.py configs/smoke.json       # 12 quick runs, ~10 min: checks the plumbing
python src/run_sweep.py configs/core.json --workers 3
python src/plots.py core
```

`configs/core.json` is the original plan's grid, before the project moved to the paper's
setup: h = 21, 5, 1; bottom-50 and minimum-variance rules; MSE, ListMLE, and SPO+ x 5 seeds
plus three baselines; training share 1, 0.5, 0.25; MLP with AdamW only, lr in {1e-3, 3e-3}
x weight decay in {1e-5, 1e-3}; at most 100 epochs, patience 10. On a 4-CPU,
10 GB slice use at most 3 workers: each holds about 0.5 GB of panel data.

### Turnover penalty

```
python src/penalty_path.py --pipeline paper       # stage 1: closed-form path, linear + MSE
sbatch slurm/penalty.sbatch                       # stage 2: configs/turnover_penalty.json
CONFIG=configs/turnover_penalty_lq.json sbatch slurm/penalty.sbatch   # linear-QLIKE at one lr
python src/penalty_figures.py
```

Adds lambda times the mean squared day-over-day change of the cross-sectionally demeaned
forecasts to each loss. Each cell keeps the grid's learning rate and weight decay; lambda
and the epoch are chosen by validation net Sharpe, and lambda = 0 is the control.

### Impulse responses and SHAP

```
sbatch slurm/impulse.sbatch                       # linear and MLP refits + surfaces
sbatch --export=ALL,MODEL=lstm,PHASE=refit slurm/impulse.sbatch       # likewise MODEL=cnn
python src/impulse_figures.py
python src/shap_lags.py --models linear mlp       # then: sbatch slurm/shap.sbatch (CNN, LSTM)
python src/shap_figures.py
```

No model weights were saved during the grid, so impulse responses use refits of each cell
at its median-validation seed (and the next seed, for a noise floor). Linear and MLP refits
reproduce their recorded runs; CNN and LSTM refits on CPUs are new draws from their cells.
Their weights (`results/impulse/surfaces/*.pt`) are committed, so SHAP and the figures can
be rerun from them. `shap_figures.py` needs only `results/shap/runs.jsonl` and
`mean_abs_shap.json` (per-run mean |SHAP| per lag).

### Ensembles and other figures

```
python src/ensemble.py                            # compute node: loads ~1.6 GB of forecasts
python src/plot_lag_weights.py --pipeline paper
python src/slide_figures.py
```

### 2025 test year and pretrained models

```
sbatch slurm/test2025_data.sbatch <path to CRSP csv.gz through 2025>
CONFIG=configs/test2025_small.json sbatch slurm/test2025_small.sbatch
sbatch -p <gpu partition> --export=ALL,CONFIG=configs/test2025_zeroshot.json slurm/test2025_fm.sbatch   # also _chronos, _ttm, _timesfm
sbatch slurm/test2025_table.sbatch test2025_small test2025_zeroshot test2025_chronos test2025_ttm test2025_timesfm
```

Train through 2022, validate on 2023-24, test on 2025, with and without the paper's filter.

## Replication of Cortesi et al.

Where we follow the paper, our code ports the logic of their code
(github.com/FedericoCortesi/finNN_code, commit `2a7b6d9`) rather than importing it; their
repository has no license, so it is not included here. Clone it into `finNN_code/`
(gitignored) to compare. Each port was checked side by side against their functions on
synthetic data:

| Step | Their code | Ours | Check |
|---|---|---|---|
| Data | `data/get_data.ipynb` (crsp.dsf x msp500list) | `download_crsp.py --paper` | same query; we read CRSP's v2 file, mapped to the legacy columns (see `data/raw/crsp/SOURCES_daily.md`) |
| Garman-Klass variance, NaN handling | `pipeline/preprocessing.py` | `volatility.py` | identical output |
| Walk-forward splits, windows, clipping, log-standard scaling | `pipeline/walkforward.py`, `pipeline_utils.py` | `normalization_and_splits.py`, `panel.py` | identical arrays |
| OLS benchmark | `benchmarks/benchmark.py` | `windows.py` | identical; test NMSE 0.5752 vs their 0.5751 on the real data |
| CNN, LSTM | `models/simplecnn.py`, `models/lstm.py`, `config/seed_runs/*` | `model.py` | same layers and initialization; identical outputs with shared weights |
| Quintile portfolio | `financial_tests/empiricals.py` | `metrics.quintile_portfolio` | identical turnover, return, volatility, Sharpe |
| Impulse responses | `benchmarks/forecast.ipynb` (`probe_num`) | `impulse.py` | identical surfaces at their deltas |
| SHAP | `benchmarks/forecast.ipynb`, cell 45 | `shap_lags.py` | same sampled rows; identical values |

Deliberate differences: our MLP is smaller (32-32, not 512-256-256-128); training (losses,
optimizers, tuning grid, epochs) is ours; the impulse grid is finer (41 deltas, not 25);
"standard" scaling works on copies (theirs scales in place, so its test arrays depend on the
pandas version; the paper's "logstandard" setting is unaffected); and our main design
winsorizes instead of dropping rows (below).

## S&P 500 data (CRSP via WRDS)

Needs a WRDS account (MIT: Kerberos access, or register via Sloan Technology Services,
stshelp@mit.edu). CRSP data are licensed, so the CSVs are git-ignored; only the provenance
files `data/raw/crsp/SOURCES*.md` are committed.

```
python src/download_crsp.py --dry-run                         # show the SQL
python src/download_crsp.py --user YOUR_WRDS_USERNAME          # monthly, 1963-07 to 2024-12
python src/download_crsp.py --user YOUR_WRDS_USERNAME --paper  # daily, as in Cortesi et al.
```

Not committed, because they are CRSP data or derived per stock: `data/processed/`, saved
test forecasts (`results/*/forecasts/`), per-day portfolio series, and the per-row SHAP
inputs and values (`results/shap/*.npz`). Rerunning the analyses that read them needs WRDS
access.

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
- **Validation selection.** Epochs (early stopping) and the hyperparameter grid (lr x weight
  decay) are chosen by each loss's own validation loss (`train.SELECT_BY`); for min-var the
  validation loss uses the validation correlation.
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
