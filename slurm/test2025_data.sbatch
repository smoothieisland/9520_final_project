#!/bin/bash
# CRSP file -> data/processed/through_2025/, coverage, split dates and row counts.
#   sbatch slurm/test2025_data.sbatch [path to the CRSP csv.gz]
#SBATCH --job-name=t25-data
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source slurm/env_2025.sh; set -e
CRSP=${1:-$HOME/9520_data/crsp_a_indexes.csv.gz}
python -W ignore - "$CRSP" <<'PY'
import sys, pandas as pd
r = pd.read_csv(sys.argv[1], usecols=["INDNO", "PERMNO", "DlyCalDt", "MbrEndDt"])
m = r[r.DlyCalDt >= "2025"].groupby("DlyCalDt").PERMNO.nunique()
print(f"raw: {len(r):,} rows, index {list(r.INDNO.unique())}, {r.DlyCalDt.min()} to {r.DlyCalDt.max()}, membership to {r.MbrEndDt.max()}, "
      f"rows after their membership ended: {int((r.DlyCalDt > r.MbrEndDt).sum())}")
print(f"2025 on: {len(m)} days, members per day min/median/max {m.min()}/{m.median():g}/{m.max()}")
PY
python src/volatility.py --path "$CRSP" --end 2099-12-31 --out data/processed/through_2025
python src/panel_2025.py
