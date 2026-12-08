# Same Forecast Error, Different Portfolios?

## Project scope
When volatility forecasters tie on test error, how much of their downstream trading behavior is set by the model, the optimizer, and the training loss? 


Cortesi et al. (arXiv 2603.02620) show that S&P 500 volatility forecasters trained with MSE all reach test NMSE ≈ 0.575 yet trade very differently; we add the training loss (MSE, QLIKE, pairwise ranking, decision-focused SPO+) as a third factor and attribute the differences. Since the original plan (`plan.tex`) we switched from forecasting returns for a top-k portfolio to forecasting volatility for a low-volatility (bottom-k) portfolio, to avoid return-driven turnover (`updated_plan.tex`).

## Claim
For next-day S&P 500 volatility forecasters, the training loss, not the optimizer, determines which stocks a low-volatility portfolio holds and how much it trades: ranking losses trade about 25% less than MSE at a small cost in forecast error, while changing the optimizer moves the portfolio no more than changing the random seed.

## Evidence
- **Data.** CRSP daily S&P 500 constituents during membership, 2000–2024; Garman–Klass variance; 100 daily log-variance lags → next-day log variance; chronological 3:1:1 split (test 2019-12 to 2024-12, 1,256 days, ~490 stocks a day).

- **Decision and metrics.** Each day, hold the 100 stocks with the lowest forecast, equally weighted. Forecast: test NMSE (raw, and after a validation-fit linear calibration), daily Spearman rank correlation. Decision: normalized regret against the hindsight bottom-100, daily one-way turnover, realized portfolio volatility, Sharpe gross and net of 10 bps. Attribution: ANOVA variance shares across runs; disagreement between runs differing in one factor.


- **Comparisons.** Closed-form OLS, HAR and trailing volatility. Our re-implementation of the paper's pipeline gives OLS test NMSE 0.5752 (paper: 0.5751).


- **Runs so far.** Main grid: {linear, MLP} × {SGD, SGD+momentum, AdamW, Muon} × {MSE, QLIKE, pairwise, SPO+} × 5 seeds; 496 tuning fits at seed 0 (learning rate × weight decay, chosen by each loss's own validation loss), 159 final runs.


  - On the 31 cells that trained at their tuned step size, the loss explains 96% of the variance in turnover and 90% in regret; the optimizer explains about 1%.
  - Pairwise and SPO+ vs. MSE (matched model, optimizer, seed): turnover −0.053 and −0.048 (from ~0.21), regret −0.008, rank correlation +0.009, calibrated NMSE +0.03, net Sharpe +0.06.
  - Share of the 100 held names that differ between two runs: 3.9% when only the seed differs, 3.8% when only the optimizer differs, 6.3% for the model, 9.0% for the loss.
  - Full tables and figures: `checkpoint.pdf`, `results/grid/summary.md`, `figures/grid/`.
- **Reproduce** (on the ORCD cluster; setup and data steps in `README.md`):
  ```
  jid=$(sbatch --parsable slurm/grid.sbatch) && sbatch --dependency=afterok:$jid slurm/analysis.sbatch
  ```
  We ran the same code over several jobs on `mit_preemptable` (the grids were widened once mid-run); the single command above has not been rerun end to end, and CPU thread scheduling may change results in the last digits.

## Limits
- One chronological split and one test period (2020–2024, including the 2020 crash): seeds capture training noise, not market-path uncertainty. Sharpe differences in particular are within noise (seed explains 26% of gross-Sharpe variance).
- No sequence models yet (LSTM/CNN), which is where the paper finds its largest optimizer effects; our optimizer null result may be specific to the linear model and a small MLP.
- Our turnover is daily for a fixed bottom-100 portfolio; we have not matched the paper's portfolio construction or turnover definition, so the comparison with its threefold turnover spread is not yet like for like.
- One training failure (linear model, plain SGD, QLIKE) is excluded from the attribution; including it lowers the loss's share of turnover variance from 96% to 63%. QLIKE with SGD+momentum has one untrainable initialization (4 seeds).
- Training is capped at 50 epochs with early stopping; slow optimizers at small step sizes may be under-trained.
- Regret uses the noisy next-day Garman–Klass proxy; realized portfolio volatility ranks the losses slightly differently (ranking losses ~1% higher).
- Tests run with a minimal pytest stand-in (no pytest or cvxpy in the environment); the 2 cvxpy reference tests have not run.

## Provenance
- **Claude (Claude Code, Opus 5.5) wrote**, in sessions on Oct 28–29: `updated_plan.tex`; `checkpoint.tex` (text, tables, figures); the volatility pipeline in `src/` (`panel.py`, `rules.py`, `qp.py` generalization, `losses.py`, `model.py`, `optim.py` including the Muon implementation, `train.py`, `baselines.py`, `metrics.py`, `experiment.py`, `run_sweep.py`, `grid_sweep.py`, `grid_analysis.py`, `plots.py`, `threads.py`); `configs/`; `slurm/`; and the tests in `tests/`. It also chose the step-size fallback rule and the exclusion of the failed cell, both stated in `checkpoint.tex`.
- **Checked by Claude:** unit tests (losses against finite differences and brute force, rules against scipy, backtest by hand), the OLS replication against the paper's 0.5751, and the headline numbers in `checkpoint.tex` cross-checked against the generated `results/grid/summary.md`.
- **Checked by us:** [TODO: what you reviewed and how].
- **Predates this course / other sources:** the research question and loss/optimizer framing follow Kailey Simons' report outline; the data pipeline follows Cortesi et al.'s public code (finNN_code). [TODO: confirm who wrote `src/download_crsp.py`, `src/volatility.py`, `src/windows.py`, and the Oct 20–27 commits.]

## What's next
Is the optimizer effect that Cortesi et al. report a property of sequence architectures? Settle it by adding an LSTM (or 1D CNN) and running MSE × {SGD, SGD+momentum, AdamW, Muon} × 5 seeds on a GPU node: if runs that differ only in the optimizer disagree on clearly more of their held names than runs that differ only in the seed (now 3.8% vs. 3.9%), the optimizer matters for those models; otherwise the loss is the lever.
