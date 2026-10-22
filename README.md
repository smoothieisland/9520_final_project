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
data/raw/                unmodified Fama-French downloads; provenance in data/raw/SOURCES.md
data/calibration/        noise-model calibration (FF25, 1963-07 to 1994-12)
data/synthetic/          generated seed files (not committed; regenerate below)
src/data.py              Fama-French reader and calibration
src/synthetic.py         synthetic generator and get_dataset()
src/make_synthetic.py    writes synthetic seed files
tests/                   checks for the reader, calibration, and generator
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

## Tests

```
pip install pytest   # not in requirements.txt
python -m pytest tests
```
